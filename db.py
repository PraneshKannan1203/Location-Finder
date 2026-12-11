"""
SQLite persistence for the single-engine restartable location pipeline.
Stores both `jobs` and `companies` (rows keyed by (job_id, website)),
plus `domain_cache` and `homepage_cache`.
"""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from config import DB_PATH

OUTPUT_COLUMNS = [
    "company_name",
    "address",
    "full_address",
    "city",
    "state",
    "country",
    "pincode",
    "multiple_locations",
    "source",
    "source_url",
    "evidence",
    "confidence",
    "status",
    "needs_review_reason",
    "error",
    "needs_review",
    "attempts",
    "enriched_at",
    "search_queries",
    "source_links",
    "stage0_status",
    "stage0_reason",
    "final_url",
    "http_code",
    "business_type",
    "business_type_confidence",
    "business_type_evidence",
    "business_type_method",
]

_CLASS_COLS = (
    "business_type",
    "business_type_confidence",
    "business_type_evidence",
    "business_type_method",
)

# Failures that only mean "could not reach it this time": never cache these.
_TRANSIENT_REASONS = {"timeout", "http_5xx", "connect_error", "connection_refused"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class LocationDB:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA busy_timeout=5000;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                filename TEXT DEFAULT '',
                file_path TEXT DEFAULT '',
                total_rows INTEGER DEFAULT 0,
                locating_total INTEGER DEFAULT 0,
                stage TEXT DEFAULT 'queued',
                status TEXT DEFAULT 'queued',
                error_message TEXT DEFAULT '',
                result_path TEXT DEFAULT '',
                csv_path TEXT DEFAULT '',
                dead_links_path TEXT DEFAULT '',
                sheet_url TEXT DEFAULT '',
                created_at TEXT DEFAULT '',
                finished_at TEXT DEFAULT ''
            )
            """
        )

        # Check if companies table exists without job_id (migrate safely)
        cur = self.conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='companies'")
        if cur.fetchone():
            cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(companies)").fetchall()}
            if "job_id" not in cols:
                self.conn.execute("ALTER TABLE companies RENAME TO companies_legacy_v1")

        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS companies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL DEFAULT 'cli',
                input_name TEXT,
                website TEXT NOT NULL,
                linkedin_url TEXT,
                company_name TEXT,
                address TEXT,
                full_address TEXT DEFAULT '',
                city TEXT,
                state TEXT,
                country TEXT,
                pincode TEXT,
                multiple_locations INTEGER DEFAULT 0,
                source TEXT DEFAULT '',
                source_url TEXT DEFAULT '',
                evidence TEXT DEFAULT '',
                confidence TEXT DEFAULT '',
                status TEXT DEFAULT 'pending',
                needs_review_reason TEXT DEFAULT '',
                error TEXT DEFAULT '',
                needs_review INTEGER DEFAULT 0,
                attempts INTEGER DEFAULT 0,
                enriched_at TEXT DEFAULT '',
                search_queries TEXT DEFAULT '',
                source_links TEXT DEFAULT '',
                stage0_status TEXT DEFAULT '',
                stage0_reason TEXT DEFAULT '',
                final_url TEXT DEFAULT '',
                http_code INTEGER DEFAULT 0,
                business_type TEXT DEFAULT '',
                business_type_confidence TEXT DEFAULT '',
                business_type_evidence TEXT DEFAULT '',
                business_type_method TEXT DEFAULT '',
                UNIQUE(job_id, website)
            )
            """
        )
        for col, col_def in (
            ("full_address", "TEXT DEFAULT ''"),
            ("needs_review_reason", "TEXT DEFAULT ''"),
            ("search_queries", "TEXT DEFAULT ''"),
            ("source_links", "TEXT DEFAULT ''"),
            ("stage0_status", "TEXT DEFAULT ''"),
            ("stage0_reason", "TEXT DEFAULT ''"),
            ("final_url", "TEXT DEFAULT ''"),
            ("http_code", "INTEGER DEFAULT 0"),
            ("business_type", "TEXT DEFAULT ''"),
            ("business_type_confidence", "TEXT DEFAULT ''"),
            ("business_type_evidence", "TEXT DEFAULT ''"),
            ("business_type_method", "TEXT DEFAULT ''"),
        ):
            try:
                self.conn.execute(f"ALTER TABLE companies ADD COLUMN {col} {col_def}")
            except sqlite3.OperationalError:
                pass

        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS homepage_cache (
                domain TEXT PRIMARY KEY,
                final_url TEXT NOT NULL,
                html TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS domain_cache (
                domain TEXT PRIMARY KEY,
                result_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------
    # Jobs table helpers
    # ------------------------------------------------------------------

    def create_job(self, job_id: str, filename: str, file_path: str, total_rows: int) -> dict[str, Any]:
        now = _utc_now()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO jobs (
                job_id, filename, file_path, total_rows, stage, status, created_at
            ) VALUES (?, ?, ?, ?, 'queued', 'queued', ?)
            """,
            (job_id, filename, str(file_path), total_rows, now),
        )
        self.conn.commit()
        return self.get_job(job_id) or {}

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [job_id]
        self.conn.execute(f"UPDATE jobs SET {cols} WHERE job_id = ?", vals)
        self.conn.commit()

    def mark_interrupted_jobs(self) -> list[str]:
        """Mark any unfinished jobs from a previous server run as 'interrupted'."""
        rows = self.conn.execute(
            "SELECT job_id FROM jobs WHERE stage IN ('checking', 'locating', 'running') OR status = 'running'"
        ).fetchall()
        ids = [r["job_id"] for r in rows]
        if ids:
            self.conn.execute(
                """
                UPDATE jobs SET stage = 'interrupted', status = 'interrupted'
                WHERE stage IN ('checking', 'locating', 'running') OR status = 'running'
                """
            )
            self.conn.commit()
        return ids

    # ------------------------------------------------------------------
    # Caches
    # ------------------------------------------------------------------

    def get_homepage_cache(self, domain: str) -> Optional[tuple[str, str]]:
        row = self.conn.execute(
            "SELECT final_url, html FROM homepage_cache WHERE domain = ?", (domain,)
        ).fetchone()
        return (row["final_url"], row["html"]) if row else None

    def set_homepage_cache(self, domain: str, final_url: str, html: str) -> None:
        if not html:
            return
        self.conn.execute(
            "INSERT OR REPLACE INTO homepage_cache (domain, final_url, html, updated_at) VALUES (?, ?, ?, ?)",
            (domain, final_url, html, _utc_now()),
        )
        self.conn.commit()

    def get_cached_domain(self, domain: str, max_age_days: Optional[float] = None) -> Optional[dict[str, Any]]:
        """Return the cached result, or None if missing or older than `max_age_days`."""
        row = self.conn.execute(
            "SELECT result_json, updated_at FROM domain_cache WHERE domain = ?", (domain,)
        ).fetchone()
        if not row:
            return None
        if max_age_days is not None:
            try:
                saved = datetime.strptime(row["updated_at"], "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc)
                if datetime.now(timezone.utc) - saved > timedelta(days=max_age_days):
                    return None
            except (ValueError, TypeError):
                return None
        try:
            return json.loads(row["result_json"])
        except Exception:
            return None

    def set_cached_domain(self, domain: str, data: dict[str, Any]) -> None:
        if data.get("status") in ("pending", "error", "processing", "checking", "locating"):
            return
        if data.get("stage0_reason") in _TRANSIENT_REASONS or data.get("error") in _TRANSIENT_REASONS:
            return
        self.conn.execute(
            "INSERT OR REPLACE INTO domain_cache (domain, result_json, updated_at) VALUES (?, ?, ?)",
            (domain, json.dumps(data, ensure_ascii=False), _utc_now()),
        )
        self.conn.commit()

    # ------------------------------------------------------------------
    # Rows (companies) helpers
    # ------------------------------------------------------------------

    def upsert_input_rows(self, rows: list[dict[str, str]], job_id: str = "cli") -> int:
        inserted = 0
        for r in rows:
            website = (r.get("website") or "").strip()
            if not website:
                continue
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO companies (job_id, input_name, website, linkedin_url, company_name, status)
                VALUES (?, ?, ?, ?, ?, 'pending')
                """,
                (job_id, r.get("input_name", ""), website, r.get("linkedin_url", ""), r.get("input_name", "")),
            )
            inserted += cur.rowcount
        self.conn.commit()
        return inserted

    def get_resumable_rows(self, job_id: str = "cli") -> list[dict[str, Any]]:
        cur = self.conn.execute(
            """
            SELECT * FROM companies
            WHERE job_id = ? AND status IN ('pending', 'processing', 'checking', 'locating', 'error')
            ORDER BY id ASC
            """,
            (job_id,),
        )
        return [dict(row) for row in cur.fetchall()]

    def mark_processing(self, row_id: int) -> None:
        self.conn.execute("UPDATE companies SET status = 'processing' WHERE id = ?", (row_id,))
        self.conn.commit()

    def save_stage0_result(
        self,
        row_id: int,
        stage0_status: str,
        stage0_reason: str,
        final_url: str,
        http_code: int,
        final_row_status: Optional[str] = None,
    ) -> None:
        if final_row_status:
            self.conn.execute(
                """
                UPDATE companies SET
                    stage0_status = ?,
                    stage0_reason = ?,
                    final_url = ?,
                    http_code = ?,
                    status = ?,
                    error = ?,
                    needs_review = 0,
                    enriched_at = ?
                WHERE id = ?
                """,
                (stage0_status, stage0_reason, final_url, http_code, final_row_status, stage0_reason, _utc_now(), row_id),
            )
        else:
            self.conn.execute(
                """
                UPDATE companies SET
                    stage0_status = ?,
                    stage0_reason = ?,
                    final_url = ?,
                    http_code = ?,
                    status = 'locating'
                WHERE id = ?
                """,
                (stage0_status, stage0_reason, final_url, http_code, row_id),
            )
        self.conn.commit()

    def save_result(self, row_id: int, data: dict[str, Any], increment_attempt: bool = True) -> None:
        attempts_sql = "attempts + 1" if increment_attempt else "attempts"
        self.conn.execute(
            f"""
            UPDATE companies SET
                company_name = ?,
                address = ?,
                full_address = ?,
                city = ?,
                state = ?,
                country = ?,
                pincode = ?,
                multiple_locations = ?,
                source = ?,
                source_url = ?,
                evidence = ?,
                confidence = ?,
                status = ?,
                needs_review_reason = ?,
                error = ?,
                needs_review = ?,
                attempts = {attempts_sql},
                enriched_at = ?,
                search_queries = ?,
                source_links = ?,
                stage0_status = COALESCE(NULLIF(?, ''), stage0_status),
                stage0_reason = COALESCE(NULLIF(?, ''), stage0_reason),
                final_url = COALESCE(NULLIF(?, ''), final_url),
                http_code = CASE WHEN ? > 0 THEN ? ELSE http_code END,
                business_type = COALESCE(NULLIF(?, ''), business_type),
                business_type_confidence = COALESCE(NULLIF(?, ''), business_type_confidence),
                business_type_evidence = COALESCE(NULLIF(?, ''), business_type_evidence),
                business_type_method = COALESCE(NULLIF(?, ''), business_type_method)
            WHERE id = ?
            """,
            (
                data.get("company_name") or "",
                data.get("address") or "",
                data.get("full_address") or "",
                data.get("city") or "",
                data.get("state") or "",
                data.get("country") or "",
                data.get("pincode") or "",
                1 if data.get("multiple_locations") else 0,
                data.get("source") or "",
                data.get("source_url") or "",
                data.get("evidence") or "",
                data.get("confidence") or "",
                data.get("status") or "pending",
                data.get("needs_review_reason") or "",
                data.get("error") or "",
                1 if data.get("needs_review") else 0,
                _utc_now(),
                data.get("search_queries") or "",
                data.get("source_links") or "",
                data.get("stage0_status") or "",
                data.get("stage0_reason") or "",
                data.get("final_url") or "",
                int(data.get("http_code") or 0),
                int(data.get("http_code") or 0),
                data.get("business_type") or "",
                data.get("business_type_confidence") or "",
                data.get("business_type_evidence") or "",
                data.get("business_type_method") or "",
                row_id,
            ),
        )
        self.conn.commit()

    def save_classification(self, row_id: int, data: dict[str, Any]) -> None:
        """Store only the business-type fields (used when a row is classified before it is located)."""
        self.conn.execute(
            """
            UPDATE companies SET
                business_type = ?, business_type_confidence = ?,
                business_type_evidence = ?, business_type_method = ?
            WHERE id = ?
            """,
            tuple(data.get(c) or "" for c in _CLASS_COLS) + (row_id,),
        )
        self.conn.commit()

    def update_row_review(
        self,
        row_id: int,
        address: str,
        full_address: str,
        city: str,
        pincode: str,
    ) -> Optional[dict[str, Any]]:
        self.conn.execute(
            """
            UPDATE companies SET
                address = ?,
                full_address = ?,
                city = ?,
                pincode = ?,
                status = 'found',
                needs_review = 0,
                needs_review_reason = ''
            WHERE id = ?
            """,
            (address, full_address, city, pincode, row_id),
        )
        self.conn.commit()
        row = self.conn.execute("SELECT * FROM companies WHERE id = ?", (row_id,)).fetchone()
        return dict(row) if row else None

    def get_all_rows(self, job_id: Optional[str] = None) -> list[dict[str, Any]]:
        if job_id is not None:
            cur = self.conn.execute("SELECT * FROM companies WHERE job_id = ? ORDER BY id ASC", (job_id,))
        else:
            cur = self.conn.execute("SELECT * FROM companies ORDER BY id ASC")
        return [dict(row) for row in cur.fetchall()]

    def get_job_counts(self, job_id: str) -> dict[str, int]:
        rows = self.get_all_rows(job_id)
        total = len(rows)
        checked = sum(1 for r in rows if r.get("stage0_status"))
        working = sum(1 for r in rows if r.get("stage0_status") in ("working", "blocked"))
        website_down = sum(1 for r in rows if r.get("status") == "website_down")
        parked = sum(1 for r in rows if r.get("status") == "parked")
        down = website_down + parked
        found = sum(1 for r in rows if r.get("status") == "found")
        needs_review = sum(1 for r in rows if r.get("status") == "needs_review")
        not_found = sum(1 for r in rows if r.get("status") == "not_found")
        error = sum(1 for r in rows if r.get("status") == "error")
        pending = sum(1 for r in rows if r.get("status") in ("pending", "processing", "checking", "locating"))
        located = sum(
            1 for r in rows
            if r.get("stage0_status") in ("working", "blocked")
            and r.get("status") in ("found", "needs_review", "not_found", "error")
        )
        processed = total - pending
        return {
            "total": total,
            "checked": checked,
            "working": working,
            "down": down,
            "website_down": website_down,
            "parked": parked,
            "located": located,
            "processed": processed,
            "found": found,
            "needs_review": needs_review,
            "not_found": not_found,
            "error": error,
            "pending": pending,
        }

    def summary_counts(self, job_id: Optional[str] = None) -> dict[str, Any]:
        rows = self.get_all_rows(job_id)
        by_status: dict[str, int] = {}
        by_source: dict[str, int] = {}
        needs_review_count = 0
        for r in rows:
            st = r["status"] or "pending"
            by_status[st] = by_status.get(st, 0) + 1
            src = r["source"] or "none"
            by_source[src] = by_source.get(src, 0) + 1
            if r["needs_review"]:
                needs_review_count += 1
        return {
            "total": len(rows),
            "by_status": by_status,
            "by_source": by_source,
            "needs_review": needs_review_count,
        }
