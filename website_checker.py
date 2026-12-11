"""
Stage 0: Website Check
----------------------
Checks each URL before running the location pipeline:
  - Normalizes URL (strip spaces, add https://).
  - Tries https, then http, then www / non-www variants.
  - Follows redirects (cross-domain redirects still count as working).
  - Uses httpx with browser User-Agent, 10s timeout, concurrency 50, max 2 attempts,
    and certifi CA bundle.
  - Classifies each site as:
      working       HTTP 200-399 with a real site behind it
      blocked       HTTP 401/403/405/406/429/451 or bot-challenge page (alive -> goes to locator)
      parked        loads, but there is no real site: parked / "domain for sale", redirect to a
                    parking host, default server page, suspended / expired, "under construction",
                    or almost no text -> skip locator
      website_down  DNS error, connection refused, SSL error on both https & http,
                    timeout, HTTP 404/410/5xx, or a "soft 404" homepage -> skip locator
  - Never retries DNS errors.
  - Sites that failed for a *transient* reason (timeout, 5xx, connect error) get one
    slower second-chance check before being reported as down, so a slow site is not
    mislabelled as dead.
"""

import asyncio
import re
import socket
import ssl
from dataclasses import dataclass
from typing import Callable, Optional
from urllib.parse import urlparse, urlunparse

import certifi
import httpx
from bs4 import BeautifulSoup

from config import BROWSER_HEADERS, STAGE0_CONCURRENCY

STAGE0_TIMEOUT = 10.0
STAGE0_MAX_ATTEMPTS = 2

PARKED_PHRASES = (
    "domain is for sale",
    "this domain is for sale",
    "buy this domain",
    "domain for sale",
    "this domain is parked",
    "domain parking",
    "parked free",
    "is available for purchase",
    "inquire about this domain",
    "hugedomains.com",
    "sedoparking",
    "godaddy.com/domainsearch",
    "afternic.com",
    "dan.com",
)

DEFAULT_PAGE_PHRASES = (
    "welcome to nginx",
    "apache2 ubuntu default page",
    "apache2 debian default page",
    "test page for the apache http server",
    "it works!",
    "iis windows server",
    "internet information services",
    "default web site page",
    "web server's default page",
    "index of /",
    "congratulations! your website is created",
    "this is the default page",
    "plesk default page",
    "cpanel default page",
)

SUSPENDED_PHRASES = (
    "account suspended",
    "this account has been suspended",
    "this site has been suspended",
    "website has been suspended",
    "domain has expired",
    "this domain has expired",
    "domain expired",
    "domain name has expired",
    "renew your domain",
    "bandwidth limit exceeded",
    "this website is no longer available",
    "this site is no longer available",
    "no longer in service",
)

UNDER_CONSTRUCTION_PHRASES = (
    "under construction",
    "coming soon",
    "website is under maintenance",
    "site is under maintenance",
    "down for maintenance",
    "temporarily unavailable",
    "we'll be back soon",
    "we will be back soon",
    "launching soon",
    "site is being updated",
    "website is being updated",
)

# Hosts a dead domain is often redirected to by a registrar / parking service.
PARKING_HOSTS = (
    "hugedomains.com",
    "sedo.com",
    "sedoparking.com",
    "dan.com",
    "afternic.com",
    "godaddy.com",
    "parkingcrew.net",
    "bodis.com",
    "above.com",
    "domainsponsor.com",
    "uniregistry.com",
    "namecheap.com",
    "squadhelp.com",
    "brandbucket.com",
    "buydomains.com",
)

# Second-level public suffixes, so "shop.example.co.in" -> "example.co.in".
_SECOND_LEVEL_SUFFIXES = {
    "co.in", "net.in", "org.in", "gov.in", "ac.in", "edu.in", "res.in", "firm.in", "gen.in", "ind.in",
    "co.uk", "org.uk", "ac.uk", "com.au", "net.au", "org.au", "co.nz", "co.za", "com.sg", "com.my",
    "com.br", "com.cn", "co.jp", "com.hk", "co.ae", "com.pk", "com.bd", "com.lk",
}

# Reasons that mean "we could not reach it this time", not "it is dead".
TRANSIENT_REASONS = frozenset({"timeout", "http_5xx", "connect_error", "connection_refused"})
RECHECK_TIMEOUT = 25.0
RECHECK_CONCURRENCY = 10

BOT_CHALLENGE_PHRASES = (
    "just a moment...",
    "attention required! | cloudflare",
    "cf-browser-verification",
    "verify you are human",
    "checking your browser before accessing",
    "enable javascript and cookies to continue",
    "access denied",
    "px-captcha",
    "bot protection",
)


@dataclass
class WebsiteCheckResult:
    input_url: str
    stage0_status: str      # working | blocked | parked | website_down
    stage0_reason: str      # ok | http_403 | http_429 | bot_challenge | parked_page | empty_content | dns_error | timeout | ssl_error | connection_refused | http_5xx | http_4xx
    final_url: str = ""
    http_code: int = 0
    homepage_html: str = ""
    offsite_redirect: bool = False   # alive, but final URL is on a different registrable domain

    @property
    def should_locate(self) -> bool:
        return self.stage0_status in ("working", "blocked")


def normalize_url(raw: str) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return None
    if "://" not in s:
        s = "https://" + s
    return s


def _build_url_candidates(normalized_url: str) -> list[str]:
    """
    Generate ordered candidates:
      1. https://<host>
      2. http://<host>
      3. https://<toggled-www host>
      4. http://<toggled-www host>
    """
    parsed = urlparse(normalized_url)
    host = parsed.netloc
    path = parsed.path or "/"
    toggled_host = host[4:] if host.lower().startswith("www.") else f"www.{host}"

    raw_list = [
        urlunparse(("https", host, path, parsed.params, parsed.query, "")),
        urlunparse(("http", host, path, parsed.params, parsed.query, "")),
        urlunparse(("https", toggled_host, path, parsed.params, parsed.query, "")),
        urlunparse(("http", toggled_host, path, parsed.params, parsed.query, "")),
    ]
    seen: set[str] = set()
    out: list[str] = []
    for u in raw_list:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def _is_dns_error(exc: Exception) -> bool:
    if isinstance(exc, socket.gaierror):
        return True
    cause = getattr(exc, "__cause__", None)
    if isinstance(cause, socket.gaierror):
        return True
    msg = str(exc).lower()
    return any(
        k in msg
        for k in (
            "nodename nor servname",
            "name or service not known",
            "temporary failure in name resolution",
            "getaddrinfo failed",
            "no address associated with hostname",
        )
    )


def _is_ssl_error(exc: Exception) -> bool:
    if isinstance(exc, ssl.SSLError):
        return True
    cause = getattr(exc, "__cause__", None)
    if isinstance(cause, ssl.SSLError):
        return True
    msg = str(exc).lower()
    return "ssl" in msg or "certificate" in msg or "tls" in msg


def _is_connection_refused(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "connection refused" in msg or "errno 61" in msg or "errno 111" in msg


def _visible_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    return re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()


def registrable_domain(host: str) -> str:
    """Return the registrable domain of a host (example.co.in for shop.example.co.in)."""
    host = (host or "").lower().split(":")[0].strip(".")
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    if ".".join(parts[-2:]) in _SECOND_LEVEL_SUFFIXES:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _is_parking_host(host: str) -> bool:
    reg = registrable_domain(host)
    return any(reg == h or reg.endswith("." + h) for h in PARKING_HOSTS)


def _page_title(html: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title>", html or "", re.IGNORECASE | re.DOTALL)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


_SOFT_404_TITLE_RE = re.compile(r"\b404\b|page not found|not found|no longer exists|does not exist", re.IGNORECASE)


def _classify_response(resp: httpx.Response, origin_host: str = "") -> tuple[str, str, str]:
    """
    Classify an HTTP response into (stage0_status, stage0_reason, homepage_html).

    `origin_host` is the host the user supplied; when the final URL lands on a
    different registrable domain the site is still "working" but the reason is
    `ok_redirected_offsite` so it can be double-checked, and a redirect to a
    known parking / registrar host is reported as parked.
    """
    code = resp.status_code
    html = resp.text or ""
    lower = html.lower()

    if code == 403:
        return "blocked", "http_403", html
    if code == 429:
        return "blocked", "http_429", html
    if code in (401, 405, 406, 407, 451):
        return "blocked", f"http_{code}", html
    if code >= 500:
        return "website_down", "http_5xx", ""
    if code in (404, 410):
        return "website_down", f"http_{code}", ""

    if 200 <= code < 400:
        if any(p in lower for p in BOT_CHALLENGE_PHRASES) and len(html) < 25000:
            return "blocked", "bot_challenge", html

        final_host = urlparse(str(resp.url)).netloc.lower()
        offsite = bool(
            origin_host
            and final_host
            and registrable_domain(final_host) != registrable_domain(origin_host)
        )
        if offsite and _is_parking_host(final_host):
            return "parked", "redirect_to_parking", ""

        text = _visible_text(html)
        text_lower = text.lower()
        if any(p in text_lower for p in PARKED_PHRASES) or any(p in lower for p in ("sedoparking", "hugedomains.com")):
            return "parked", "parked_page", ""

        # Pages that load fine but are not a real business site. The length guards keep
        # a real site that merely mentions "coming soon" in one section from matching.
        if len(text) < 1500 and any(p in text_lower for p in DEFAULT_PAGE_PHRASES):
            return "parked", "default_server_page", ""
        if len(text) < 1500 and any(p in text_lower for p in SUSPENDED_PHRASES):
            return "parked", "suspended_or_expired", ""
        if len(text) < 600 and any(p in text_lower for p in UNDER_CONSTRUCTION_PHRASES):
            return "parked", "under_construction", ""

        # "Soft 404": HTTP 200 but the page itself says it was not found.
        if len(text) < 800 and _SOFT_404_TITLE_RE.search(_page_title(html)):
            return "website_down", "soft_404", ""

        # Almost no text AND not a rich JS SPA bundle
        has_app_bundle = ("<script" in lower and len(html) > 5000) or ('id="root"' in lower) or ('id="__next"' in lower)
        if len(text) < 30 and not has_app_bundle:
            return "parked", "empty_content", ""

        return "working", ("ok_redirected_offsite" if offsite else "ok"), html

    return "website_down", f"http_{code}", ""


async def _probe_ignoring_ssl(norm_url: str, origin_host: str, timeout: float) -> Optional[WebsiteCheckResult]:
    """One un-verified HTTPS GET to tell "bad certificate" apart from "site is down"."""
    parsed = urlparse(norm_url)
    https_url = urlunparse(("https", parsed.netloc, parsed.path or "/", parsed.params, parsed.query, ""))
    try:
        async with httpx.AsyncClient(
            headers=BROWSER_HEADERS, follow_redirects=True, verify=False, timeout=httpx.Timeout(timeout)
        ) as probe_client:
            resp = await probe_client.get(https_url)
    except Exception:
        return None
    status, reason, html = _classify_response(resp, origin_host=origin_host)
    if status not in ("working", "blocked", "parked"):
        return None
    if status == "working":
        reason = "ok_ssl_invalid"
    return WebsiteCheckResult(
        input_url=norm_url,
        stage0_status=status,
        stage0_reason=reason,
        final_url=str(resp.url),
        http_code=resp.status_code,
        homepage_html=html if status == "working" else "",
    )


async def check_single_website(
    client: httpx.AsyncClient,
    raw_url: str,
    timeout: float = STAGE0_TIMEOUT,
) -> WebsiteCheckResult:
    norm = normalize_url(raw_url)
    if not norm:
        return WebsiteCheckResult(
            input_url=raw_url or "",
            stage0_status="website_down",
            stage0_reason="invalid_url",
        )

    candidates = _build_url_candidates(norm)
    origin_host = urlparse(norm).netloc.lower()
    last_reason = "connect_error"
    saw_ssl = False
    saw_timeout = False
    saw_5xx = False
    saw_refused = False
    definite_down: Optional[tuple[str, int, str]] = None   # (reason, http_code, final_url)
    dns_failed_hosts: set[str] = set()

    for url in candidates:
        host = urlparse(url).netloc.lower()
        if host in dns_failed_hosts:
            continue

        for attempt in range(STAGE0_MAX_ATTEMPTS):
            try:
                resp = await client.get(url, timeout=timeout)
                status, reason, html = _classify_response(resp, origin_host=origin_host)
                if status in ("working", "blocked", "parked"):
                    return WebsiteCheckResult(
                        input_url=norm,
                        stage0_status=status,
                        stage0_reason=reason,
                        final_url=str(resp.url),
                        http_code=resp.status_code,
                        homepage_html=html if status == "working" else "",
                        offsite_redirect=(reason == "ok_redirected_offsite"),
                    )
                if status == "website_down" and reason not in TRANSIENT_REASONS:
                    # A definite answer (404 / 410 / soft 404). Remember it, but still try the
                    # http:// and www variants: https://example.com can 404 while www works.
                    definite_down = (reason, resp.status_code, str(resp.url))
                    last_reason = reason
                    break
                if reason == "http_5xx":
                    saw_5xx = True
                    last_reason = "http_5xx"
                    if attempt == 0:
                        await asyncio.sleep(0.5)
                        continue
                else:
                    last_reason = reason
                break
            except httpx.TimeoutException:
                saw_timeout = True
                last_reason = "timeout"
                if attempt == 0:
                    await asyncio.sleep(0.5)
                    continue
                break
            except (httpx.ConnectError, httpx.RemoteProtocolError, ssl.SSLError, OSError) as exc:
                if _is_dns_error(exc):
                    dns_failed_hosts.add(host)
                    last_reason = "dns_error"
                    break  # NEVER retry DNS errors
                if _is_ssl_error(exc):
                    saw_ssl = True
                    last_reason = "ssl_error"
                    break  # Move immediately to http:// or www variant
                if _is_connection_refused(exc):
                    saw_refused = True
                    last_reason = "connection_refused"
                else:
                    last_reason = "connect_error"
                if attempt == 0:
                    await asyncio.sleep(0.5)
                    continue
                break
            except Exception:
                last_reason = "connect_error"
                break

    # Certificate problems (very often a missing intermediate cert) make certifi reject sites
    # that browsers open fine. Probe once without verification: if it answers, the site is
    # alive, so report it that way, flagged, rather than as "down".
    if saw_ssl and not definite_down:
        probe = await _probe_ignoring_ssl(norm, origin_host, timeout)
        if probe is not None:
            return probe

    if definite_down and not (saw_timeout or saw_5xx):
        return WebsiteCheckResult(
            input_url=norm,
            stage0_status="website_down",
            stage0_reason=definite_down[0],
            final_url=definite_down[2],
            http_code=definite_down[1],
        )

    if saw_ssl and not saw_5xx:
        final_reason = "ssl_error"
    elif saw_timeout:
        final_reason = "timeout"
    elif saw_5xx:
        final_reason = "http_5xx"
    elif saw_refused:
        final_reason = "connection_refused"
    else:
        final_reason = last_reason

    return WebsiteCheckResult(
        input_url=norm,
        stage0_status="website_down",
        stage0_reason=final_reason,
    )


def _is_transient_down(res: WebsiteCheckResult) -> bool:
    return res.stage0_status == "website_down" and res.stage0_reason in TRANSIENT_REASONS


async def check_websites_batch(
    urls: list[str],
    concurrency: int = STAGE0_CONCURRENCY,
    on_checked: Optional[Callable[[WebsiteCheckResult], None]] = None,
    recheck_transient: bool = True,
) -> list[WebsiteCheckResult]:
    """
    Run Stage 0 website checks concurrently using certifi CA bundle.

    With `recheck_transient` (default), sites that failed for a transient reason are
    re-checked once with a longer timeout and lower concurrency before being reported
    as down. `on_checked` fires exactly once per URL, with the final result.
    """
    sem = asyncio.Semaphore(concurrency)
    results: list[Optional[WebsiteCheckResult]] = [None] * len(urls)

    async with httpx.AsyncClient(
        headers=BROWSER_HEADERS,
        follow_redirects=True,
        verify=certifi.where(),
        timeout=httpx.Timeout(STAGE0_TIMEOUT),
    ) as client:

        async def _check(u: str, timeout: float, hard_limit: float) -> WebsiteCheckResult:
            try:
                return await asyncio.wait_for(check_single_website(client, u, timeout=timeout), timeout=hard_limit)
            except asyncio.TimeoutError:
                return WebsiteCheckResult(
                    input_url=normalize_url(u) or u,
                    stage0_status="website_down",
                    stage0_reason="timeout",
                )

        async def _worker(idx: int, u: str) -> None:
            async with sem:
                res = await _check(u, STAGE0_TIMEOUT, 45.0)
                results[idx] = res
                if on_checked is not None and not (recheck_transient and _is_transient_down(res)):
                    on_checked(res)

        await asyncio.gather(*(_worker(i, u) for i, u in enumerate(urls)))

        if recheck_transient:
            retry_idx = [i for i, r in enumerate(results) if r is not None and _is_transient_down(r)]
            if retry_idx:
                sem2 = asyncio.Semaphore(RECHECK_CONCURRENCY)

                async def _recheck(idx: int) -> None:
                    async with sem2:
                        await asyncio.sleep(1.0)
                        res = await _check(urls[idx], RECHECK_TIMEOUT, 90.0)
                        results[idx] = res
                        if on_checked is not None:
                            on_checked(res)

                await asyncio.gather(*(_recheck(i) for i in retry_idx))

    return [r for r in results if r is not None]
