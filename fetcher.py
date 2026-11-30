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

from config import BROWSER_HEADERS, PLAYWRIGHT_TIMEOUT_MS

PASS1_PATHS = ["/", "/contact", "/contact-us", "/about-us", "/privacy-policy"]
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
    base_url: str, client: httpx.AsyncClient
) -> list[tuple[str, str]]:
    """Fetch PASS1_PATHS concurrently within a 30s per-site total timeout."""
    urls = []
    seen: set[str] = set()
    for p in PASS1_PATHS:
        u = urljoin(base_url.rstrip("/") + "/", p.lstrip("/"))
        if u not in seen:
            seen.add(u)
            urls.append(u)

    try:
        results = await asyncio.wait_for(
            asyncio.gather(*(_fetch_one_httpx(client, u) for u in urls)),
            timeout=SITE_TIMEOUT,
        )
        return [r for r in results if r is not None]
    except asyncio.TimeoutError:
        return []


async def fetch_pages_playwright_with_browser(
    browser: Any, base_url: str
) -> list[tuple[str, str]]:
    """Reuse a single Playwright browser instance; open/close a context per site."""
    pages_out: list[tuple[str, str]] = []
    target_urls = [
        base_url,
        urljoin(base_url.rstrip("/") + "/", "contact"),
        urljoin(base_url.rstrip("/") + "/", "contact-us"),
    ]
    context = None
    try:
        context = await browser.new_context(
            user_agent=BROWSER_HEADERS["User-Agent"],
            viewport={"width": 1280, "height": 800},
        )
        page = await context.new_page()
        for url in target_urls:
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
