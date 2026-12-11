"""
Google Sheets & Persistent Domain Cache (Phase 4)
-------------------------------------------------
- Writes extraction results to a Google Sheet in batches (default 50 rows)
  using a Google service account (gspread).
- Reads already-processed websites from the sheet on startup so a stopped job
  can resume without repeating finished websites.
- Persists a domain cache (domain_cache.json) so the same company is never
  sent to Gemini twice, even across separate runs.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import gspread
from google.oauth2.service_account import Credentials

# Exact column order required by the specification
SHEET_COLUMNS = [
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
    # Added columns are appended so existing sheets keep their column positions.
    "Business Type",
    "Type Confidence",
    "Type Evidence",
    "Website Status",
    "Website Reason",
]

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]

DEFAULT_BATCH_SIZE = 50
PROJECT_DIR = Path(__file__).resolve().parent


def _resolve_credentials_path(raw_path: str) -> Path:
    """Resolve GOOGLE_CREDENTIALS_PATH relative to the project folder if needed."""
    p = Path(raw_path)
    return p if p.is_absolute() else PROJECT_DIR / p


def is_sheets_configured() -> bool:
    """Return True if credentials file exists and GOOGLE_SHEET_ID is set."""
    creds_raw = os.getenv("GOOGLE_CREDENTIALS_PATH", "").strip()
    sheet_id = os.getenv("GOOGLE_SHEET_ID", "").strip()
    if not creds_raw or not sheet_id:
        return False
    return _resolve_credentials_path(creds_raw).is_file()


def format_sheet_row(
    website: str,
    result: dict[str, Any],
    needs_review: bool,
    processed_at: Optional[str] = None,
) -> list[Any]:
    """Convert one extraction result dict into a row matching SHEET_COLUMNS."""
    timestamp = processed_at or result.get("processed_at") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    def _clean(val: Any) -> Any:
        if val is None:
            return ""
        # Handle pandas NaN without importing pandas
        if isinstance(val, float) and val != val:
            return ""
        return val

    return [
        _clean(website),
        _clean(result.get("company_name")),
        _clean(result.get("address")),
        _clean(result.get("city")),
        _clean(result.get("state")),
        _clean(result.get("country")),
        _clean(result.get("pincode")),
        _clean(result.get("source")),
        _clean(result.get("confidence")),
        _clean(result.get("evidence")),
        _clean(result.get("status")),
        "TRUE" if needs_review else "FALSE",
        timestamp,
        _clean(result.get("business_type")),
        _clean(result.get("business_type_confidence")),
        _clean(result.get("business_type_evidence")),
        _clean(result.get("stage0_status")),
        _clean(result.get("stage0_reason")),
    ]


class SheetsWriter:
    """
    Buffered writer for Google Sheets.
    Collects rows in memory and appends them in batches (50–100 rows)
    to stay well within Google Sheets API rate limits.
    """

    def __init__(
        self,
        credentials_path: Optional[str] = None,
        sheet_id: Optional[str] = None,
        batch_size: Optional[int] = None,
        worksheet_index: int = 0,
        client: Optional[Any] = None,
    ):
        creds_raw = (credentials_path or os.getenv("GOOGLE_CREDENTIALS_PATH", "")).strip()
        self.sheet_id = (sheet_id or os.getenv("GOOGLE_SHEET_ID", "")).strip()
        env_batch = int(os.getenv("SHEETS_BATCH_SIZE", str(DEFAULT_BATCH_SIZE)))
        self.batch_size = max(1, min(100, batch_size or env_batch))
        self._buffer: list[list[Any]] = []

        if client is not None:
            self.client = client
        else:
            creds_path = _resolve_credentials_path(creds_raw)
            if not creds_path.is_file():
                raise FileNotFoundError(
                    f"Google service account file not found: {creds_path}"
                )
            creds = Credentials.from_service_account_file(str(creds_path), scopes=SCOPES)
            self.client = gspread.authorize(creds)

        if not self.sheet_id:
            raise ValueError("GOOGLE_SHEET_ID is not set in .env")

        self.spreadsheet = self.client.open_by_key(self.sheet_id)
        self.worksheet = self.spreadsheet.get_worksheet(worksheet_index)
        self._ensure_header()

    @property
    def sheet_url(self) -> str:
        """Direct browser link to the Google Sheet."""
        return f"https://docs.google.com/spreadsheets/d/{self.sheet_id}/edit"

    def _ensure_header(self) -> None:
        """Write SHEET_COLUMNS to row 1 if the worksheet is currently empty."""
        first_row = self.worksheet.row_values(1)
        if not first_row:
            self.worksheet.append_row(SHEET_COLUMNS, value_input_option="USER_ENTERED")
        elif first_row != SHEET_COLUMNS and SHEET_COLUMNS[: len(first_row)] == first_row:
            # Sheet was created before the Business Type / Website Status columns existed:
            # extend its header in place so the new columns are labelled.
            self.worksheet.update(values=[SHEET_COLUMNS], range_name="A1")

    def get_finished_websites(self) -> set[str]:
        """
        Return the set of websites already recorded in column 1 (Website).
        Used to resume a stopped job without repeating finished rows.
        """
        col_values = self.worksheet.col_values(1)
        # Skip header row ("Website") and blank cells
        return {
            v.strip().lower()
            for v in col_values[1:]
            if v and v.strip()
        }

    def add_row(
        self,
        website: str,
        result: dict[str, Any],
        needs_review: bool,
        processed_at: Optional[str] = None,
    ) -> int:
        """
        Queue a single row. Automatically flushes to Google Sheets when
        the buffer reaches batch_size. Returns number of rows flushed (0 or N).
        """
        row = format_sheet_row(website, result, needs_review, processed_at)
        self._buffer.append(row)
        if len(self._buffer) >= self.batch_size:
            return self.flush()
        return 0

    def flush(self) -> int:
        """Write all buffered rows to Google Sheets in one API call."""
        if not self._buffer:
            return 0
        rows_to_write = list(self._buffer)
        self.worksheet.append_rows(rows_to_write, value_input_option="USER_ENTERED")
        self._buffer.clear()
        return len(rows_to_write)


class DomainCache:
    """
    Persistent JSON-backed cache keyed by domain name.
    Prevents sending the same company to Gemini twice within or across runs.
    Transient errors (status == 'error') are not persisted so they retry on resume.
    """

    def __init__(self, cache_path: Optional[Path] = None):
        self.path = cache_path or (PROJECT_DIR / "domain_cache.json")
        self._data: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = raw
            except (json.JSONDecodeError, OSError):
                self._data = {}

    def save(self) -> None:
        """Persist non-error cached results to disk."""
        clean = {
            k: v for k, v in self._data.items()
            if isinstance(v, dict) and v.get("status") != "error"
        }
        self.path.write_text(
            json.dumps(clean, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def get(self, domain: str) -> Optional[dict[str, Any]]:
        return self._data.get(domain)

    def set(self, domain: str, result: dict[str, Any]) -> None:
        self._data[domain] = result

    def __contains__(self, domain: str) -> bool:
        return domain in self._data

    def __getitem__(self, domain: str) -> dict[str, Any]:
        return self._data[domain]

    def __setitem__(self, domain: str, result: dict[str, Any]) -> None:
        self._data[domain] = result

    def __len__(self) -> int:
        return len(self._data)
