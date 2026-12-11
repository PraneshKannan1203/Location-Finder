"""
Phase 4 tests: Google Sheets batching, resume, and persistent domain cache.
Run:
    ./venv/bin/python -m pytest tests/test_phase4.py -v
"""

from pathlib import Path
from unittest.mock import MagicMock

from sheets import (
    SHEET_COLUMNS,
    DomainCache,
    SheetsWriter,
    format_sheet_row,
    is_sheets_configured,
)


def _make_fake_gspread(existing_col1: list[str] | None = None):
    """Build a mock gspread client + worksheet."""
    ws = MagicMock()
    if existing_col1:
        ws.row_values.return_value = SHEET_COLUMNS
        ws.col_values.return_value = existing_col1
    else:
        ws.row_values.return_value = []
        ws.col_values.return_value = []

    spreadsheet = MagicMock()
    spreadsheet.get_worksheet.return_value = ws
    client = MagicMock()
    client.open_by_key.return_value = spreadsheet
    return client, ws


def test_sheet_columns_exact_order():
    assert SHEET_COLUMNS == [
        "Website",
        "Company Name",
        "Address",
        "City",
        "State",
        "Country",
        "Pincode",
        "Source",
        "Confidence",
        "Evidence",
        "Status",
        "Needs Review",
        "Processed At",
        "Business Type",
        "Type Confidence",
        "Type Evidence",
        "Website Status",
        "Website Reason",
    ]


def test_format_sheet_row_cleans_none_and_nan():
    row = format_sheet_row(
        "https://example.com",
        {
            "company_name": "Example Inc",
            "address": "123 Main St",
            "city": None,
            "state": float("nan"),
            "country": "USA",
            "pincode": "94105",
            "source": "website",
            "confidence": 0.9,
            "evidence": "123 Main St, USA",
            "status": "ok",
        },
        needs_review=False,
        processed_at="2026-11-28 00:00:00 UTC",
    )
    assert row == [
        "https://example.com",
        "Example Inc",
        "123 Main St",
        "",
        "",
        "USA",
        "94105",
        "website",
        0.9,
        "123 Main St, USA",
        "ok",
        "FALSE",
        "2026-11-28 00:00:00 UTC",
        "",
        "",
        "",
        "",
        "",
    ]


def test_sheets_writer_batches_and_flushes():
    client, ws = _make_fake_gspread()
    writer = SheetsWriter(sheet_id="abc123", batch_size=50, client=client)

    # Empty sheet gets header row
    ws.append_row.assert_called_once_with(SHEET_COLUMNS, value_input_option="USER_ENTERED")
    assert writer.sheet_url == "https://docs.google.com/spreadsheets/d/abc123/edit"

    # Add 49 rows -> should NOT flush yet
    for i in range(49):
        flushed = writer.add_row(f"https://co{i}.com", {"status": "ok"}, False)
        assert flushed == 0
    ws.append_rows.assert_not_called()

    # 50th row triggers batch flush of 50
    flushed = writer.add_row("https://co49.com", {"status": "ok"}, False)
    assert flushed == 50
    ws.append_rows.assert_called_once()
    assert len(ws.append_rows.call_args[0][0]) == 50

    # Add 2 more and flush manually
    writer.add_row("https://co50.com", {"status": "ok"}, True)
    writer.add_row("https://co51.com", {"status": "ok"}, False)
    assert writer.flush() == 2
    assert ws.append_rows.call_count == 2
    assert len(ws.append_rows.call_args[0][0]) == 2


def test_sheets_writer_resume_skips_finished():
    client, ws = _make_fake_gspread(
        existing_col1=["Website", "https://stripe.com", "https://github.com", ""]
    )
    writer = SheetsWriter(sheet_id="abc123", batch_size=50, client=client)
    # Header already present -> should not re-append header
    ws.append_row.assert_not_called()

    finished = writer.get_finished_websites()
    assert finished == {"https://stripe.com", "https://github.com"}


def test_domain_cache_persists_and_skips_errors(tmp_path: Path):
    cache_file = tmp_path / "domain_cache.json"
    cache = DomainCache(cache_path=cache_file)
    cache["stripe.com"] = {"company_name": "Stripe", "status": "ok", "address": "123 St"}
    cache["broken.com"] = {"status": "error", "error": "429"}
    cache.save()

    # Reload in a fresh instance (simulating process restart)
    reloaded = DomainCache(cache_path=cache_file)
    assert "stripe.com" in reloaded
    assert reloaded["stripe.com"]["company_name"] == "Stripe"
    assert "broken.com" not in reloaded


def test_is_sheets_configured(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GOOGLE_CREDENTIALS_PATH", raising=False)
    monkeypatch.delenv("GOOGLE_SHEET_ID", raising=False)
    assert is_sheets_configured() is False

    creds = tmp_path / "sa.json"
    creds.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("GOOGLE_CREDENTIALS_PATH", str(creds))
    monkeypatch.setenv("GOOGLE_SHEET_ID", "sheet_xyz")
    assert is_sheets_configured() is True
