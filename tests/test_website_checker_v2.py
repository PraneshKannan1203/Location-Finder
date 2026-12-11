import asyncio
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

import website_checker as wc

REAL = "<html><head><title>Acme Foods</title></head><body>" + ("<p>Real product content about our food range.</p>" * 30) + "</body></html>"

PAGES = {
    "/ok": (200, REAL),
    "/nginx": (200, "<html><head><title>Welcome to nginx!</title></head><body><h1>Welcome to nginx!</h1><p>If you see this page, the nginx web server is successfully installed.</p></body></html>"),
    "/suspended": (200, "<html><head><title>Suspended</title></head><body><h1>Account Suspended</h1><p>This account has been suspended.</p></body></html>"),
    "/soon": (200, "<html><head><title>Coming Soon</title></head><body><h1>Coming Soon</h1><p>Our website is under construction.</p></body></html>"),
    "/soft404": (200, "<html><head><title>404 - Page Not Found</title></head><body><h1>Oops</h1><p>Nothing here.</p></body></html>"),
    "/parked": (200, "<html><head><title>x</title></head><body><p>This domain is for sale. Buy this domain today.</p></body></html>"),
    "/mention": (200, "<html><head><title>Acme</title></head><body>" + ("<p>Genuine content about products and offices.</p>" * 40) + "<p>New range coming soon!</p></body></html>"),
    "/gone": (404, "<html><body>nope</body></html>"),
    "/forbidden": (403, "<html><body>forbidden</body></html>"),
    "/err": (503, "<html><body>down</body></html>"),
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/slow":
            time.sleep(1.5)
            code, body = 200, REAL
        else:
            code, body = PAGES.get(self.path, (404, "not found"))
        self.send_response(code)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(body.encode())


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _check(urls, **kw):
    return asyncio.run(wc.check_websites_batch(urls, concurrency=10, **kw))


@pytest.mark.parametrize("path,status,reason", [
    ("/ok", "working", "ok"),
    ("/nginx", "parked", "default_server_page"),
    ("/suspended", "parked", "suspended_or_expired"),
    ("/soon", "parked", "under_construction"),
    ("/parked", "parked", "parked_page"),
    ("/soft404", "website_down", "soft_404"),
    ("/gone", "website_down", "http_404"),
    ("/forbidden", "blocked", "http_403"),
    ("/mention", "working", "ok"),     # a real site that merely says "coming soon" must stay working
])
def test_statuses(server, path, status, reason):
    res = _check([server + path], recheck_transient=False)[0]
    assert (res.stage0_status, res.stage0_reason) == (status, reason)


def test_working_keeps_homepage_html_and_should_locate(server):
    res = _check([server + "/ok"])[0]
    assert res.should_locate and "Acme Foods" in res.homepage_html


def test_dead_sites_are_not_located(server):
    for path in ("/gone", "/nginx", "/soft404"):
        assert not _check([server + path], recheck_transient=False)[0].should_locate


def test_5xx_is_rechecked_once_then_reported_down(server):
    seen = []
    res = _check([server + "/err"], recheck_transient=True)
    assert res[0].stage0_status == "website_down" and res[0].stage0_reason == "http_5xx"


def test_on_checked_fires_exactly_once_per_url_even_with_recheck(server):
    seen = []
    _check([server + "/err", server + "/ok"], on_checked=lambda r: seen.append(r.input_url), recheck_transient=True)
    assert len(seen) == 2 and len(set(seen)) == 2


def test_dns_failure_is_down_and_not_rechecked():
    res = _check(["https://this-domain-does-not-exist-xyz123.invalid"], recheck_transient=True)[0]
    assert res.stage0_status == "website_down" and res.stage0_reason == "dns_error"


def test_registrable_domain():
    assert wc.registrable_domain("shop.example.co.in") == "example.co.in"
    assert wc.registrable_domain("www.example.com") == "example.com"
    assert wc.registrable_domain("example.com:8080") == "example.com"


def _resp(url, text, code=200):
    return httpx.Response(code, text=text, request=httpx.Request("GET", url))


def test_offsite_redirect_flagged_but_working():
    r = _resp("https://newbrand.com/", REAL)
    assert wc._classify_response(r, origin_host="oldbrand.com")[:2] == ("working", "ok_redirected_offsite")


def test_redirect_to_parking_host_is_parked():
    r = _resp("https://www.hugedomains.com/domain_profile.cfm?d=x", REAL)
    assert wc._classify_response(r, origin_host="x.com")[:2] == ("parked", "redirect_to_parking")


def test_subdomain_of_same_site_is_not_offsite():
    r = _resp("https://www.shop.example.co.in/", REAL)
    assert wc._classify_response(r, origin_host="example.co.in")[:2] == ("working", "ok")


@pytest.mark.parametrize("code", [401, 405, 406, 451])
def test_other_blocking_codes_are_alive(code):
    assert wc._classify_response(_resp("https://x.com/", "x", code), origin_host="x.com")[0] == "blocked"


@pytest.fixture(scope="module")
def https_selfsigned_server(tmp_path_factory):
    import shutil
    import ssl
    import subprocess

    if not shutil.which("openssl"):
        pytest.skip("openssl not available")
    d = tmp_path_factory.mktemp("cert")
    key, crt = str(d / "k.pem"), str(d / "c.pem")
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", crt,
         "-days", "1", "-subj", "/CN=localhost"],
        check=True, capture_output=True,
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(crt, key)
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"https://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_bad_certificate_site_is_alive_not_down(https_selfsigned_server):
    res = _check([https_selfsigned_server + "/ok"], recheck_transient=False)[0]
    assert res.stage0_status == "working"
    assert res.stage0_reason == "ok_ssl_invalid"
    assert res.should_locate and "Acme Foods" in res.homepage_html
