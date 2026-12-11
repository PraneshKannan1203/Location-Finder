import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

import ai_extractor
import fetcher
import pipeline
from db import LocationDB
from extractors import extract_relevant_snippet
from sheets import SHEET_COLUMNS, SheetsWriter


# ---------- link discovery ----------
def test_discover_links_finds_contact_and_legal_pages_on_same_site_only():
    html = """
    <a href="/pages/reach-us">Reach us</a>
    <a href="/legal/terms">Terms</a>
    <a href="https://other.com/contact">Contact (other site)</a>
    <a href="/files/brochure.pdf">About brochure</a>
    <a href="/blog/post-1">Blog</a>
    <a href="mailto:a@b.com">Mail</a>
    <a href="/contact-us">Contact</a>
    """
    out = fetcher.discover_links(html, "https://shop.com/")
    assert "https://shop.com/contact-us" in out          # contact ranked first
    assert out[0] == "https://shop.com/contact-us"
    assert "https://shop.com/pages/reach-us" in out and "https://shop.com/legal/terms" in out
    assert not any("other.com" in u or u.endswith(".pdf") or "blog" in u or "mailto" in u for u in out)


def test_discover_links_respects_exclude_and_limit():
    html = "".join(f'<a href="/contact-{i}">Contact {i}</a>' for i in range(10))
    out = fetcher.discover_links(html, "https://x.com/", limit=3, exclude={"https://x.com/contact-0"})
    assert len(out) == 3 and "https://x.com/contact-0" not in out


# ---------- AI gate ----------
def test_ai_gate_no_longer_requires_a_pincode():
    assert ai_extractor.looks_like_address_text("Registered Office: 4th Floor, Tower B, Bengaluru")
    assert ai_extractor.looks_like_address_text("Our head office is in Chennai, Tamil Nadu")
    assert ai_extractor.looks_like_address_text("Plot 5, Sector 62, Noida 201301")
    assert not ai_extractor.looks_like_address_text("Shop our new summer collection and enjoy free shipping.")


def test_ai_call_not_skipped_for_pincode_less_address(monkeypatch):
    monkeypatch.setattr(ai_extractor, "GEMINI_API_KEY", "fake")
    reached = []

    class Boom:
        def __init__(self, *a, **k):
            reached.append(1)
            raise RuntimeError("stop here: the gate was passed")

    monkeypatch.setattr(ai_extractor.genai, "Client", Boom)
    with pytest.raises(RuntimeError):
        asyncio.run(ai_extractor.extract_with_gemini_with_reason("Registered Office: 4th Floor, Tower B, Bengaluru", "https://x.com"))
    assert reached


# ---------- snippet builder ----------
def test_snippet_includes_registered_office_block_outside_footer():
    html = """<html><body><div class="x"><h3>Registered Office</h3><p>Plot 9, Phase 2, Okhla Industrial Estate, New Delhi 110020</p></div>
    <p>""" + "filler " * 300 + "</p></body></html>"
    snippet, _ = extract_relevant_snippet([("https://x.com/", html)])
    assert "Okhla Industrial Estate" in snippet


# ---------- DB cache ----------
def _age_cache(db_path, domain, days):
    conn = sqlite3.connect(db_path)
    old = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S UTC")
    conn.execute("UPDATE domain_cache SET updated_at = ? WHERE domain = ?", (old, domain))
    conn.commit()
    conn.close()


def test_dead_site_cache_expires_but_found_cache_lasts(tmp_path):
    p = tmp_path / "c.db"
    db = LocationDB(p)
    db.set_cached_domain("dead.com", {"status": "website_down", "stage0_reason": "http_404"})
    db.set_cached_domain("ok.com", {"status": "found", "city": "Pune", "business_type": "B2C"})
    _age_cache(p, "dead.com", 5)
    _age_cache(p, "ok.com", 5)
    assert pipeline._get_cached(db, "dead.com") is None          # 5 days old > 2-day dead TTL
    assert pipeline._get_cached(db, "ok.com")["city"] == "Pune"  # 5 days old < 30-day TTL
    db.close()


def test_transient_failures_are_never_cached(tmp_path):
    db = LocationDB(tmp_path / "c.db")
    db.set_cached_domain("slow.com", {"status": "website_down", "stage0_reason": "timeout"})
    db.set_cached_domain("flaky.com", {"status": "website_down", "stage0_reason": "http_5xx"})
    assert db.get_cached_domain("slow.com") is None
    assert db.get_cached_domain("flaky.com") is None
    db.close()


def test_old_cache_entries_without_business_type_are_refreshed(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CLASSIFY_BUSINESS", True)
    db = LocationDB(tmp_path / "c.db")
    db.set_cached_domain("old.com", {"status": "found", "city": "Pune"})
    assert pipeline._get_cached(db, "old.com") is None
    db.close()


def test_save_result_does_not_wipe_classification(tmp_path):
    db = LocationDB(tmp_path / "c.db")
    db.create_job("j", "f.csv", "f.csv", 1)
    db.upsert_input_rows([{"input_name": "A", "website": "https://a.com", "linkedin_url": ""}], job_id="j")
    rid = db.get_all_rows("j")[0]["id"]
    db.save_classification(rid, {"business_type": "B2B", "business_type_confidence": "high",
                                 "business_type_evidence": "wholesale", "business_type_method": "ai"})
    db.save_result(rid, {"status": "found", "city": "Pune"})           # no classification in this payload
    row = db.get_all_rows("j")[0]
    assert row["business_type"] == "B2B" and row["city"] == "Pune"
    db.close()


# ---------- Sheets header migration ----------
def test_old_sheet_header_is_extended_in_place(monkeypatch):
    old_header = SHEET_COLUMNS[:13]
    ws = MagicMock()
    ws.row_values.return_value = old_header
    ws.col_values.return_value = []
    sp = MagicMock(); sp.get_worksheet.return_value = ws
    client = MagicMock(); client.open_by_key.return_value = sp
    SheetsWriter(sheet_id="abc", client=client, batch_size=50)
    ws.update.assert_called_once_with(values=[SHEET_COLUMNS], range_name="A1")


def test_current_header_is_left_alone():
    ws = MagicMock()
    ws.row_values.return_value = list(SHEET_COLUMNS)
    ws.col_values.return_value = []
    sp = MagicMock(); sp.get_worksheet.return_value = ws
    client = MagicMock(); client.open_by_key.return_value = sp
    SheetsWriter(sheet_id="abc", client=client, batch_size=50)
    ws.update.assert_not_called()
    ws.append_row.assert_not_called()


# ---------- Playwright unavailable must not crash the job ----------
def test_pass2_survives_missing_browser(tmp_path, monkeypatch):
    import builtins
    import test_e2e_pipeline as e2e
    import threading
    from http.server import ThreadingHTTPServer

    srv = ThreadingHTTPServer(("0.0.0.0", 0), e2e.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name.startswith("playwright"):
            raise ModuleNotFoundError("No module named 'playwright'")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(pipeline, "extract_with_gemini_with_reason", e2e._no_ai)
    csv = tmp_path / "in.csv"
    csv.write_text(f"name,website\nBrightpath,http://127.0.0.5:{port}\n")
    out = asyncio.run(pipeline.run_job("j", input_file=csv, db_path=tmp_path / "t.db", use_domain_cache=False))
    srv.shutdown()
    db = LocationDB(tmp_path / "t.db")
    row = db.get_all_rows("j")[0]
    db.close()
    assert row["status"] == "not_found"           # finished normally instead of crashing
    assert row["business_type"] == "Services"
