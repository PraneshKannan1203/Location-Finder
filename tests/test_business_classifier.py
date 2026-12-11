import asyncio

import business_classifier as bc

B2C_HTML = """<html><head><title>Aurora Wear | Shop Online</title>
<meta name="description" content="Shop new arrivals. Free shipping and cash on delivery."></head>
<body><nav><a>New Arrivals</a><a>Best Sellers</a><a>Size Guide</a><a>Track Order</a></nav>
<h1>Shop the new collection</h1><button>Add to Cart</button>
<footer>Easy returns. Gift cards available. Wishlist.</footer>
<script src="https://cdn.shopify.com/s/x.js"></script></body></html>"""

B2B_HTML = """<html><head><title>Forgeline Industrial Components</title>
<meta name="description" content="OEM manufacturer and supplier for industrial customers."></head>
<body><nav><a>Industries We Serve</a><a>Request a Quote</a><a>Case Studies</a></nav>
<h1>Precision parts for enterprises</h1><p>Minimum order quantity applies. Become a distributor.
Bulk orders welcome. Contact sales for wholesale pricing.</p></body></html>"""

SERVICES_HTML = """<html><head><title>Brightpath Consulting</title>
<meta name="description" content="IT services and digital marketing consultancy."></head>
<body><nav><a>Our Services</a><a>Book a Consultation</a></nav>
<h1>Managed services and software development</h1><p>Our team of experts provides
consulting, outsourcing and implementation. Free consultation available.</p></body></html>"""

HYBRID_HTML = """<html><head><title>Mill &amp; Co</title></head><body>
<button>Add to Cart</button><p>Free shipping. Gift cards. Wishlist. New arrivals.</p>
<p>Wholesale enquiries: become a distributor, bulk orders, minimum order quantity.</p></body></html>"""

EMPTY_HTML = "<html><head><title>Home</title></head><body><p>Welcome to our site.</p></body></html>"


def _h(html):
    text, sig = bc.build_classification_text([("https://x.com/", html)])
    return bc.heuristic_classify(text, sig)


def test_heuristic_b2c():
    r = _h(B2C_HTML)
    assert r["label"] == bc.LABEL_B2C and r["confidence"] in ("high", "medium")


def test_heuristic_b2b():
    r = _h(B2B_HTML)
    assert r["label"] == bc.LABEL_B2B


def test_heuristic_services():
    r = _h(SERVICES_HTML)
    assert r["label"] == bc.LABEL_SERVICES


def test_heuristic_hybrid():
    assert _h(HYBRID_HTML)["label"] == bc.LABEL_HYBRID


def test_heuristic_unknown_when_no_signal():
    r = _h(EMPTY_HTML)
    assert r["label"] == bc.LABEL_UNKNOWN and r["confidence"] == "low"


def test_normalize_label():
    assert bc.normalize_label("b2b") == "B2B"
    assert bc.normalize_label(" B2C ") == "B2C"
    assert bc.normalize_label("Service Provider") == "Services"
    assert bc.normalize_label("B2B & B2C") == "B2B + B2C"
    assert bc.normalize_label("banana") == "Unknown"


def test_verify_quote():
    text = "TITLE: Acme\nBODY: We sell wholesale parts to distributors across India."
    assert bc.verify_quote("sell wholesale parts to distributors", text)
    assert not bc.verify_quote("we make rockets for consumers", text)
    assert not bc.verify_quote("NOT_FOUND", text)
    assert not bc.verify_quote("", text)


def test_combine_agreement_is_high_confidence():
    heur = {"label": "B2B", "confidence": "medium", "evidence": "keywords: wholesale"}
    out = bc.combine(heur, {"label": "B2B", "confidence": 0.9, "evidence": "wholesale parts"}, "ai_ok")
    assert out["business_type"] == "B2B"
    assert out["business_type_confidence"] == "high"
    assert out["business_type_method"] == "ai+keywords"


def test_combine_disagreement_is_low_and_flagged():
    heur = {"label": "B2C", "confidence": "high", "evidence": "keywords: add to cart"}
    out = bc.combine(heur, {"label": "B2B", "confidence": 0.9, "evidence": "sells to enterprises"}, "ai_ok")
    assert out["business_type"] == "B2B"
    assert out["business_type_confidence"] == "low"
    assert "keywords suggested B2C" in out["business_type_evidence"]


def test_combine_heuristic_fallback_never_high():
    heur = {"label": "B2C", "confidence": "high", "evidence": "keywords: add to cart"}
    out = bc.combine(heur, None, "ai_quota_exhausted")
    assert out["business_type"] == "B2C"
    assert out["business_type_confidence"] == "medium"
    assert "ai_quota_exhausted" in out["business_type_method"]


def test_classify_business_skips_ai_when_heuristic_decisive(monkeypatch):
    calls = []

    async def fake_ai(text, max_retries=2):
        calls.append(1)
        return None, "should_not_be_called"

    monkeypatch.setattr(bc, "classify_with_gemini", fake_ai)
    monkeypatch.setattr(bc, "CLASSIFY_BUSINESS", True)
    html = B2B_HTML + "<p>Request a demo. Book a demo. Contact sales. B2B. Enterprise-grade. For enterprises.</p>"
    out = asyncio.run(bc.classify_business([("https://x.com/", html)], ai_mode="auto"))
    assert out["business_type"] == "B2B"
    assert calls == []


def test_classify_business_uses_ai_when_unclear(monkeypatch):
    async def fake_ai(text, max_retries=2):
        return {"label": "Services", "confidence": 0.85, "evidence": "Welcome to our site."}, "ai_ok"

    monkeypatch.setattr(bc, "classify_with_gemini", fake_ai)
    monkeypatch.setattr(bc, "CLASSIFY_BUSINESS", True)
    out = asyncio.run(bc.classify_business([("https://x.com/", EMPTY_HTML)], ai_mode="auto"))
    assert out["business_type"] == "Services"
    assert out["business_type_method"] == "ai"


def test_classify_business_never_mode_makes_no_ai_call(monkeypatch):
    async def boom(text, max_retries=2):
        raise AssertionError("AI must not be called")

    monkeypatch.setattr(bc, "classify_with_gemini", boom)
    monkeypatch.setattr(bc, "CLASSIFY_BUSINESS", True)
    out = asyncio.run(bc.classify_business([("https://x.com/", B2C_HTML)], ai_mode="never"))
    assert out["business_type"] == "B2C"


def test_classify_business_no_pages(monkeypatch):
    monkeypatch.setattr(bc, "CLASSIFY_BUSINESS", True)
    out = asyncio.run(bc.classify_business([]))
    assert out["business_type"] == "Unknown" and out["business_type_method"] == "no_content"


def test_unreachable_result():
    r = bc.unreachable_result("website not working (http_404)")
    assert r["business_type"] == "Unknown" and r["business_type_method"] == "site_unreachable"
