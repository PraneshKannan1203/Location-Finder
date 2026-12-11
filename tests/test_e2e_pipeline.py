"""End-to-end run of pipeline.run_job against fake sites on a local server (no Gemini key needed)."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import business_classifier
import pipeline
from db import LocationDB

STORE = """<html><head><title>Aurora Wear | Shop Online</title>
<script type="application/ld+json">{"@context":"https://schema.org","@type":"Organization","name":"Aurora Wear Pvt Ltd",
"address":{"@type":"PostalAddress","streetAddress":"14 Marine Drive","addressLocality":"Mumbai",
"addressRegion":"Maharashtra","postalCode":"400020","addressCountry":"IN"}}</script>
<script src="https://cdn.shopify.com/s/x.js"></script></head>
<body><nav><a>New Arrivals</a><a>Best Sellers</a><a>Track Order</a></nav>
<h1>Shop the collection</h1><button>Add to Cart</button><p>Free shipping. Gift cards. Wishlist. Easy returns.</p>""" + "<p>More shop text for the page body.</p>" * 20 + "</body></html>"

INDUSTRIAL = """<html><head><title>Forgeline Industrial Components</title></head><body>
<nav><a>Industries We Serve</a><a>Request a Quote</a><a>Case Studies</a></nav>
<h1>Precision parts for enterprises</h1><p>OEM manufacturer and supplier. Minimum order quantity applies. Become a distributor. Bulk orders. Contact sales.</p>""" + "<p>Quality engineering for industrial customers.</p>" * 20 + """
<footer>Registered Office: Plot 12, MIDC Industrial Area, Bhosari, Pune, Maharashtra 411026</footer></body></html>"""

CONSULTING = """<html><head><title>Brightpath Consulting</title></head><body>
<nav><a>Our Services</a><a>Book a Consultation</a></nav>
<h1>Managed services and software development</h1><p>Our team of experts provides consulting, outsourcing and implementation. Free consultation.</p>""" + "<p>We help clients grow with advisory work.</p>" * 20 + "</body></html>"

NGINX = "<html><head><title>Welcome to nginx!</title></head><body><h1>Welcome to nginx!</h1><p>The nginx web server is successfully installed.</p></body></html>"

SITES = {  # host -> (status, body)
    "127.0.0.1": (200, STORE),
    "127.0.0.2": (404, "gone"),
    "127.0.0.3": (200, INDUSTRIAL),
    "127.0.0.4": (200, NGINX),
    "127.0.0.5": (200, CONSULTING),
}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        code, body = SITES.get(host, (404, "x"))
        # Only the homepage exists on each fake site.
        if self.path not in ("/", ""):
            code, body = 404, "not found"
        self.send_response(code)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(body.encode())


@pytest.fixture(scope="module")
def port():
    srv = ThreadingHTTPServer(("0.0.0.0", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def test_full_job(tmp_path, port, monkeypatch):
    # Deterministic: no network AI calls in this test.
    monkeypatch.setattr(pipeline, "extract_with_gemini_with_reason", _no_ai)
    monkeypatch.setattr(business_classifier, "GEMINI_API_KEY", "")
    monkeypatch.setattr(business_classifier, "CLASSIFY_BUSINESS", True)
    monkeypatch.setattr(pipeline, "CLASSIFY_BUSINESS", True)

    csv = tmp_path / "in.csv"
    csv.write_text(
        "name,website\n"
        + "\n".join(f"{n},http://127.0.0.{i}:{port}" for i, n in
                    [(1, "Aurora Wear"), (2, "Ghost Co"), (3, "Forgeline"), (4, "Default Page Co"), (5, "Brightpath")])
    )
    db_path = tmp_path / "t.db"
    asyncio.run(pipeline.run_job("job1", input_file=csv, db_path=db_path, use_domain_cache=False))

    db = LocationDB(db_path)
    rows = {r["input_name"]: r for r in db.get_all_rows("job1")}
    db.close()

    # Working store: address from JSON-LD, classified B2C
    a = rows["Aurora Wear"]
    assert a["stage0_status"] == "working"
    assert a["city"] == "Mumbai" and a["pincode"] == "400020"
    assert a["business_type"] == "B2C"
    assert a["business_type_confidence"] in ("medium", "high")

    # Dead site: reported down, with the reason, and not "classified" by guesswork
    g = rows["Ghost Co"]
    assert g["status"] == "website_down" and g["stage0_reason"] == "http_404"
    assert g["business_type"] == "Unknown" and g["business_type_method"] == "site_unreachable"

    # Industrial: address from the footer, classified B2B
    f = rows["Forgeline"]
    assert f["pincode"] == "411026" and "Pune" in (f["city"] or "")
    assert f["business_type"] == "B2B"

    # Default server page: not a real site
    d = rows["Default Page Co"]
    assert d["status"] == "parked" and d["stage0_reason"] == "default_server_page"

    # Consulting site with no address: not found, but still classified and flagged for review
    b = rows["Brightpath"]
    assert b["status"] == "not_found"
    assert b["business_type"] == "Services"


async def _no_ai(snippet, source_url, max_retries=2):
    return None, "ai_disabled_in_test"
