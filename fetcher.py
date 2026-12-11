"""
Fast 2-Stage Page Fetcher
-------------------------
- Pass 1 (httpx): homepage + /contact, /contact-us, /about-us, /privacy-policy.
  10s per request, 30s per site total, max 2 attempts.
  Retries ONLY on network errors and 429; never retries DNS/dead-domain errors.
- Pass 2 (Playwright): reuses ONE headless Chromium browser instance for the
  entire job, opening/closing lightweight contexts per site.
"""

import asyncio
import socket
from typing import Any, Optional
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from config import BROWSER_HEADERS, PLAYWRIGHT_TIMEOUT_MS

PASS1_PATHS = [
    "/",
    "/contact",
    "/contact-us",
    "/pages/contact-us",
    "/pages/contact",
    "/about-us",
    "/investors",
    "/investor-relations",
    "/store-locator",
    "/privacy-policy",
    "/about",
    "/terms-and-conditions",
    "/terms-of-service",
    "/policies/terms-of-service",
    "/policies/contact-information",
    "/pages/about-us",
]
PASS1_SUBPATHS = [p for p in PASS1_PATHS if p != "/"]
REQUEST_TIMEOUT = 10.0
SITE_TIMEOUT = 30.0


def normalize_url(raw: str) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return None
    if "://" not in s:
        s = "https://" + s
    return s


def domain_of(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


def _is_dns_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    if isinstance(exc, socket.gaierror):
        return True
    return any(
        k in msg
        for k in ("nodename nor servname", "name or service not known", "temporary failure in name resolution", "getaddrinfo failed")
    )


def _is_usable_html(html: str) -> bool:
    if not html or len(html.strip()) < 300:
        return False
    lower = html.lower()
    if "access denied" in lower and len(html) < 2000:
        return False
    if "enable javascript" in lower and len(html) < 2500:
        return False
    return True


# Link text / href fragments that usually lead to a page listing the company's address.
_LINK_HINTS = (
    "contact", "about", "reach-us", "reach us", "find-us", "locate", "store-locator", "our-stores",
    "legal", "terms", "imprint", "corporate", "registered", "head-office", "headoffice",
    "our stores", "find a store", "store locator", "investor", "company-profile", "who-we-are", "policies/",
)
_LINK_SKIP_EXT = (".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".zip", ".mp4", ".webp", ".doc", ".docx", ".xls", ".xlsx")


def discover_links(html: str, base_url: str, limit: int = 5, exclude: Optional[set[str]] = None) -> list[str]:
    """
    Find same-site links on a page whose URL or label suggests contact / about / legal
    content. Real sites rarely use the exact paths in PASS1_PATHS, so following what the
    homepage itself links to finds many addresses the fixed list misses.
    """
    exclude = {u.rstrip("/") for u in (exclude or set())}
    base_host = urlparse(base_url).netloc.lower().removeprefix("www.")
    found: list[tuple[int, str]] = []
    seen: set[str] = set()
    try:
        soup = BeautifulSoup(html or "", "html.parser")
    except Exception:
        return []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        url = urljoin(base_url, href).split("#")[0]
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            continue
        if parsed.netloc.lower().removeprefix("www.") != base_host:
            continue
        if parsed.path.lower().endswith(_LINK_SKIP_EXT):
            continue
        key = url.rstrip("/")
        if key in seen or key in exclude or key == base_url.rstrip("/"):
            continue
        label = " ".join(a.get_text(" ", strip=True).lower().split())[:60]
        hay = f"{parsed.path.lower()} {label}"
        if any(h in hay for h in _LINK_HINTS):
            seen.add(key)
            # Contact pages are the most likely to hold an address.
            score = 0 if "contact" in hay else (1 if any(k in hay for k in ("locat", "store", "about", "reach", "find-us")) else 2)
            found.append((score, url))
    found.sort(key=lambda t: t[0])
    return [u for _, u in found[:limit]]


async def _fetch_one_httpx(
    client: httpx.AsyncClient, url: str
) -> Optional[tuple[str, str]]:
    for attempt in range(2):  # max 2 attempts
        try:
            resp = await client.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200 and _is_usable_html(resp.text):
                return (str(resp.url), resp.text)
            if resp.status_code == 429 and attempt == 0:
                await asyncio.sleep(1.5)
                continue
            return None
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            if _is_dns_error(exc) or attempt == 1:
                return None
            await asyncio.sleep(1.0)
        except Exception:
            return None
    return None


async def fetch_pages_httpx(
    base_url: str,
    client: httpx.AsyncClient,
    cached_homepage: Optional[tuple[str, str]] = None,
) -> list[tuple[str, str]]:
    """
    Fetch subpaths concurrently within a 30s per-site total timeout.
    Reuses cached_homepage (final_url, html) from Stage 0 so '/' is never fetched twice.
    """
    effective_base = (cached_homepage[0] if cached_homepage and cached_homepage[0] else base_url)
    paths = PASS1_SUBPATHS if cached_homepage else PASS1_PATHS

    urls = []
    seen: set[str] = set()
    for p in paths:
        u = urljoin(effective_base.rstrip("/") + "/", p.lstrip("/"))
        if u not in seen:
            seen.add(u)
            urls.append(u)

    pages: list[tuple[str, str]] = []
    if cached_homepage and _is_usable_html(cached_homepage[1]):
        pages.append(cached_homepage)

    try:
        results = await asyncio.wait_for(
            asyncio.gather(*(_fetch_one_httpx(client, u) for u in urls)),
            timeout=SITE_TIMEOUT,
        )
        pages.extend(r for r in results if r is not None)
    except asyncio.TimeoutError:
        pass

    # Second round: follow the contact / about / legal links the homepage itself points to.
    if pages:
        try:
            extra = discover_links(pages[0][1], pages[0][0] or effective_base, exclude={u for u, _ in pages} | seen)
            if extra:
                more = await asyncio.wait_for(
                    asyncio.gather(*(_fetch_one_httpx(client, u) for u in extra)),
                    timeout=SITE_TIMEOUT / 2,
                )
                pages.extend(r for r in more if r is not None)
        except asyncio.TimeoutError:
            pass
    return pages


async def fetch_pages_playwright_with_browser(
    browser: Any, base_url: str
) -> list[tuple[str, str]]:
    """Reuse a single Playwright browser instance; open/close a context per site."""
    pages_out: list[tuple[str, str]] = []
    target_urls = [
        base_url,
        urljoin(base_url.rstrip("/") + "/", "contact"),
        urljoin(base_url.rstrip("/") + "/", "contact-us"),
        urljoin(base_url.rstrip("/") + "/", "pages/contact-us"),
        urljoin(base_url.rstrip("/") + "/", "pages/contact"),
    ]
    context = None
    try:
        context = await browser.new_context(
            user_agent=BROWSER_HEADERS["User-Agent"],
            viewport={"width": 1280, "height": 800},
            ignore_https_errors=True,   # sites with a broken cert chain still load in real browsers
        )
        page = await context.new_page()
        queue = list(target_urls)
        discovered = False
        i = 0
        while i < len(queue):
            url = queue[i]
            i += 1
            try:
                await page.goto(
                    url,
                    wait_until="domcontentloaded",
                    timeout=min(PLAYWRIGHT_TIMEOUT_MS, 10000),
                )
                await page.wait_for_timeout(1200)
                html = await page.content()
                if _is_usable_html(html):
                    pages_out.append((page.url, html))
                    if not discovered:
                        # Menus built by JavaScript only exist after rendering: follow them too.
                        discovered = True
                        queue.extend(discover_links(html, page.url, limit=3, exclude=set(queue)))
            except Exception:
                continue
    except Exception:
        pass
    finally:
        if context is not None:
            try:
                await context.close()
            except Exception:
                pass
    return pages_out


async def fetch_pages_playwright(base_url: str) -> list[tuple[str, str]]:
    """Convenience wrapper that launches a temporary browser for single-site callers."""
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        return []
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            try:
                return await fetch_pages_playwright_with_browser(browser, base_url)
            finally:
                await browser.close()
    except Exception:
        return []
