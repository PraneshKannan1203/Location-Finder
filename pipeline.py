"""
3-Pass High-Speed Head-Office Location Pipeline
-----------------------------------------------
Target: ~5,000 websites in ~3 hours.
  - Pass 1 (concurrency=20): httpx fetch + JSON-LD / regex (no AI)
  - Pass 2 (concurrency=4):  Playwright (1 shared browser) + JSON-LD / regex
  - Pass 3 (concurrency=5):  Gemini Flash (snippet only) -> Google Places
  - Max 1 concurrent request per domain; domain deduplication & DB caching.
  - Saves every row to SQLite immediately; batches Google Sheets (50-100 rows).

Usage:
    ./venv/bin/python pipeline.py test_18_companies.csv
"""

import argparse
import asyncio
import time
from pathlib import Path
from typing import Any, Optional

import httpx
import pandas as pd

from ai_extractor import QuotaExhaustedError, extract_with_gemini
from config import BROWSER_HEADERS, DB_PATH, MAX_WEB_SEARCH_ROWS, PROJECT_DIR, USE_PLACES, USE_WEB_SEARCH
from db import OUTPUT_COLUMNS, LocationDB
from extractors import (
    PINCODE_RE,
    _match_city,
    clean_address_text,
    derive_city_from_pincode,
    derive_state,
    extract_indian_address_regex,
    extract_jsonld,
    extract_relevant_snippet,
    has_junk_text,
)
from fetcher import (
    domain_of,
    fetch_pages_httpx,
    fetch_pages_playwright_with_browser,
    normalize_url,
)
from places import lookup_google_places
from sheets import SheetsWriter, is_sheets_configured
from web_search import search_company_web

PASS1_CONCURRENCY = 20
PASS2_CONCURRENCY = 4
PASS3_CONCURRENCY = 5
WEB_SEARCH_CONCURRENCY = 3


def _finalize_result(res: dict[str, Any], input_name: str) -> dict[str, Any]:
    """Clean address, normalize 6-digit pincode, derive city/state from pincode, set status."""
    if not res.get("company_name"):
        res["company_name"] = input_name
    addr = clean_address_text(res.get("address") or "")
    res["address"] = addr
    ev = res.get("evidence") or ""

    # Rule: use pincode from address text if present; never use a pincode absent from address/evidence
    addr_pin_m = PINCODE_RE.search(addr)
    pin = addr_pin_m.group(1) if addr_pin_m else str(res.get("pincode") or "").strip()
    if pin.endswith(".0"):
        pin = pin[:-2]
    if pin and pin not in addr and pin not in ev:
        pin = ""
    res["pincode"] = pin

    # Rule: derive city from pincode lookup, else known Indian city in address
    city = derive_city_from_pincode(pin) or _match_city(addr)
    res["city"] = city

    # Rule: derive state from pincode or city
    derived_st = derive_state(pin, city)
    state = derived_st or res.get("state") or ""
    res["state"] = state

    mismatch = False
    if pin and derived_st and state and derived_st.lower() != state.lower():
        mismatch = True

    if not pin or pin not in ev:
        res["confidence"] = "low"

    needs_rev = (
        res.get("confidence") == "low"
        or bool(res.get("multiple_locations"))
        or bool(res.get("store_only"))
        or not city
        or mismatch
        or has_junk_text(addr)
    )
    res["status"] = "needs_review" if needs_rev else "found"
    res["needs_review"] = needs_rev
    res["error"] = "pincode mismatch" if mismatch else ""
    return res


def _save_and_buffer(
    db: LocationDB,
    sheets_writer: Optional[SheetsWriter],
    row: dict[str, Any],
    data: dict[str, Any],
    increment_attempt: bool = True,
) -> None:
    db.save_result(row["id"], data, increment_attempt=increment_attempt)
    dom = domain_of(row["website"])
    db.set_cached_domain(dom, data)
    if sheets_writer is not None:
        sheets_writer.add_row(row["website"], data, bool(data.get("needs_review")))


def load_input_rows(file_path: Path) -> list[dict[str, str]]:
    df = (
        pd.read_csv(file_path)
        if file_path.suffix.lower() == ".csv"
        else pd.read_excel(file_path)
    )
    name_col = next(
        (c for c in df.columns if "name" in str(c).lower() or "brand" in str(c).lower()),
        df.columns[0],
    )
    web_col = next(
        (c for c in df.columns if any(k in str(c).lower() for k in ("website", "url", "domain", "site"))),
        df.columns[1] if len(df.columns) > 1 else df.columns[0],
    )
    li_col = next((c for c in df.columns if "linkedin" in str(c).lower()), None)

    seen_domains: set[str] = set()
    rows: list[dict[str, str]] = []
    for _, r in df.iterrows():
        url = normalize_url(r[web_col])
        if not url:
            continue
        dom = domain_of(url)
        if dom in seen_domains:
            continue
        seen_domains.add(dom)
        rows.append({
            "input_name": str(r[name_col]).strip() if pd.notna(r[name_col]) else "",
            "website": url,
            "linkedin_url": str(r[li_col]).strip() if (li_col and pd.notna(r[li_col])) else "",
        })
    return rows


def export_results_csv(db: LocationDB, out_path: Path) -> None:
    rows = db.get_all_rows()
    export_cols = ["input_name", "website", "linkedin_url"] + OUTPUT_COLUMNS
    df = pd.DataFrame(rows)
    for col in export_cols:
        if col not in df.columns:
            df[col] = ""
    df[export_cols].to_csv(out_path, index=False)


async def run_pipeline(
    input_file: Path, db_path: Path = DB_PATH, out_csv: Path | None = None
) -> dict[str, Any]:
    job_t0 = time.perf_counter()
    db = LocationDB(db_path)
    sheets_writer: Optional[SheetsWriter] = None
    if is_sheets_configured():
        sheets_writer = SheetsWriter(batch_size=50)

    try:
        input_rows = load_input_rows(input_file)
        inserted = db.upsert_input_rows(input_rows)
        todo = db.get_resumable_rows()

        # Check domain cache before starting
        uncached_todo: list[dict[str, Any]] = []
        cached_hits = 0
        for row in todo:
            cached = db.get_cached_domain(domain_of(row["website"]))
            if cached and cached.get("status") in ("found", "needs_review", "not_found"):
                db.save_result(row["id"], cached, increment_attempt=False)
                cached_hits += 1
            else:
                uncached_todo.append(row)

        print(
            f"Loaded {len(input_rows)} unique domains ({inserted} new). "
            f"Cached: {cached_hits}, To process: {len(uncached_todo)}."
        )

        domain_sems: dict[str, asyncio.Semaphore] = {}

        def _dom_sem(url: str) -> asyncio.Semaphore:
            d = domain_of(url)
            if d not in domain_sems:
                domain_sems[d] = asyncio.Semaphore(1)  # max 1 concurrent per domain
            return domain_sems[d]

        pages_by_id: dict[int, list[tuple[str, str]]] = {}
        unresolved: list[dict[str, Any]] = []

        # ------------------------------------------------------------------
        # PASS 1: httpx + JSON-LD / regex (concurrency 20)
        # ------------------------------------------------------------------
        p1_t0 = time.perf_counter()
        p1_sem = asyncio.Semaphore(PASS1_CONCURRENCY)
        p1_solved = 0

        async def _pass1(row: dict[str, Any], client: httpx.AsyncClient) -> None:
            nonlocal p1_solved
            async with p1_sem, _dom_sem(row["website"]):
                db.mark_processing(row["id"])
                pages = await fetch_pages_httpx(row["website"], client)
                if pages:
                    pages_by_id[row["id"]] = pages
                    res = extract_jsonld(pages) or extract_indian_address_regex(pages)
                    if res:
                        final = _finalize_result(res, row["input_name"])
                        _save_and_buffer(db, sheets_writer, row, final)
                        p1_solved += 1
                        return
                unresolved.append(row)

        async with httpx.AsyncClient(
            headers=BROWSER_HEADERS, follow_redirects=True, timeout=httpx.Timeout(10.0)
        ) as http_client:
            await asyncio.gather(*(_pass1(r, http_client) for r in uncached_todo))

        p1_elapsed = time.perf_counter() - p1_t0
        p1_avg = p1_elapsed / len(uncached_todo) if uncached_todo else 0.0
        print(f"Pass 1 (httpx + code): solved {p1_solved}/{len(uncached_todo)} in {p1_elapsed:.1f}s (avg {p1_avg:.2f}s/row)")

        # ------------------------------------------------------------------
        # PASS 2: Playwright (concurrency 4, 1 shared browser)
        # ------------------------------------------------------------------
        p2_t0 = time.perf_counter()
        p2_input = [r for r in unresolved if r["id"] not in pages_by_id]
        p2_still_unresolved = [r for r in unresolved if r["id"] in pages_by_id]
        p2_solved = 0

        if p2_input:
            from playwright.async_api import async_playwright

            p2_sem = asyncio.Semaphore(PASS2_CONCURRENCY)
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)

                async def _pass2(row: dict[str, Any]) -> None:
                    nonlocal p2_solved
                    async with p2_sem, _dom_sem(row["website"]):
                        pages = await fetch_pages_playwright_with_browser(browser, row["website"])
                        if pages:
                            pages_by_id[row["id"]] = pages
                            res = extract_jsonld(pages) or extract_indian_address_regex(pages)
                            if res:
                                res["source"] = "playwright"
                                final = _finalize_result(res, row["input_name"])
                                _save_and_buffer(db, sheets_writer, row, final)
                                p2_solved += 1
                                return
                        p2_still_unresolved.append(row)

                await asyncio.gather(*(_pass2(r) for r in p2_input))
                await browser.close()

        p2_elapsed = time.perf_counter() - p2_t0
        p2_avg = p2_elapsed / len(p2_input) if p2_input else 0.0
        print(f"Pass 2 (Playwright):   solved {p2_solved}/{len(p2_input)} in {p2_elapsed:.1f}s (avg {p2_avg:.2f}s/row)")

        # ------------------------------------------------------------------
        # PASS 3: Gemini (snippet only) + Google Places (concurrency 5)
        # ------------------------------------------------------------------
        p3_t0 = time.perf_counter()
        p3_sem = asyncio.Semaphore(PASS3_CONCURRENCY)
        p3_solved = 0

        async def _pass3(row: dict[str, Any], client: httpx.AsyncClient) -> None:
            nonlocal p3_solved
            async with p3_sem, _dom_sem(row["website"]):
                pages = pages_by_id.get(row["id"], [])
                res = None
                if pages:
                    snippet, primary_url = extract_relevant_snippet(pages)
                    try:
                        res = await extract_with_gemini(snippet, primary_url)
                    except QuotaExhaustedError as qe:
                        _save_and_buffer(
                            db,
                            sheets_writer,
                            row,
                            {
                                "company_name": row["input_name"],
                                "status": "pending",
                                "error": f"429/quota deferred: {qe}"[:200],
                                "needs_review": False,
                            },
                            increment_attempt=False,
                        )
                        return

                if not res and USE_PLACES:
                    res = await lookup_google_places(client, row["input_name"], row["website"])

                if res:
                    final = _finalize_result(res, row["input_name"])
                    _save_and_buffer(db, sheets_writer, row, final)
                    p3_solved += 1
                else:
                    _save_and_buffer(
                        db,
                        sheets_writer,
                        row,
                        {
                            "company_name": row["input_name"],
                            "status": "not_found",
                            "source": "",
                            "needs_review": True,
                            "error": "No address found across Pass 1-3",
                        },
                    )

        async with httpx.AsyncClient(
            headers=BROWSER_HEADERS, follow_redirects=True, timeout=httpx.Timeout(10.0)
        ) as http_client:
            await asyncio.gather(*(_pass3(r, http_client) for r in p2_still_unresolved))

        p3_elapsed = time.perf_counter() - p3_t0
        p3_avg = p3_elapsed / len(p2_still_unresolved) if p2_still_unresolved else 0.0
        print(f"Pass 3 (AI + Places):  solved {p3_solved}/{len(p2_still_unresolved)} in {p3_elapsed:.1f}s (avg {p3_avg:.2f}s/row)")

        # ------------------------------------------------------------------
        # PASS 4 (Last Resort): web_search (concurrency 3, USE_WEB_SEARCH)
        # ------------------------------------------------------------------
        if USE_WEB_SEARCH:
            ws_candidates = [
                r for r in db.get_all_rows()
                if r.get("status") == "not_found"
            ][:MAX_WEB_SEARCH_ROWS]
            print(f"{len(ws_candidates)} rows will use web search (estimated {len(ws_candidates)} queries)")

            if ws_candidates:
                ws_t0 = time.perf_counter()
                ws_sem = asyncio.Semaphore(WEB_SEARCH_CONCURRENCY)
                ws_solved = 0
                ws_rejected = 0
                ws_review = 0

                async def _pass_ws(row: dict[str, Any]) -> None:
                    nonlocal ws_solved, ws_rejected, ws_review
                    dom = domain_of(row["website"])
                    cached = db.get_cached_domain(dom)
                    if cached and cached.get("source") == "web_search":
                        _save_and_buffer(db, sheets_writer, row, cached, increment_attempt=False)
                        ws_solved += 1
                        ws_review += 1
                        return

                    async with ws_sem, _dom_sem(row["website"]):
                        try:
                            res, reason = await search_company_web(row["input_name"] or "", dom)
                        except QuotaExhaustedError as qe:
                            _save_and_buffer(
                                db,
                                sheets_writer,
                                row,
                                {
                                    "company_name": row["input_name"],
                                    "status": "pending",
                                    "error": f"429/quota deferred: {qe}"[:200],
                                    "needs_review": False,
                                },
                                increment_attempt=False,
                            )
                            return

                        if res:
                            _save_and_buffer(db, sheets_writer, row, res)
                            ws_solved += 1
                            if res.get("needs_review"):
                                ws_review += 1
                        else:
                            if reason.startswith("rejected:"):
                                ws_rejected += 1
                            _save_and_buffer(
                                db,
                                sheets_writer,
                                row,
                                {
                                    "company_name": row["input_name"],
                                    "status": "not_found",
                                    "source": "",
                                    "needs_review": True,
                                    "error": f"web_search: {reason}"[:200],
                                },
                            )

                await asyncio.gather(*(_pass_ws(r) for r in ws_candidates))
                ws_elapsed = time.perf_counter() - ws_t0
                ws_avg = ws_elapsed / len(ws_candidates)
                print(
                    f"Pass 4 (web_search):   attempted={len(ws_candidates)}, solved={ws_solved}, "
                    f"rejected={ws_rejected}, sent_to_review={ws_review}, avg={ws_avg:.2f}s/row"
                )

        if sheets_writer is not None:
            sheets_writer.flush()

        csv_path = out_csv or (PROJECT_DIR / "results.csv")
        export_results_csv(db, csv_path)
        total_elapsed = time.perf_counter() - job_t0
        summary = db.summary_counts()
        summary["total_elapsed_s"] = round(total_elapsed, 2)
        print(f"\nTotal time: {total_elapsed:.1f}s | Exported {csv_path}")
        return summary
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Pass Head-Office Location Pipeline")
    parser.add_argument("file", help="Input CSV or Excel file")
    parser.add_argument("--db", default=str(DB_PATH), help="SQLite DB path")
    parser.add_argument("--out", default=str(PROJECT_DIR / "results.csv"), help="Output CSV path")
    args = parser.parse_args()

    summary = asyncio.run(run_pipeline(Path(args.file), Path(args.db), Path(args.out)))
    print("\n=== SUMMARY ===")
    print(f"Total: {summary['total']} | Needs review: {summary['needs_review']} | Time: {summary['total_elapsed_s']}s")
    print(f"By status: {summary['by_status']}")
    print(f"By source: {summary['by_source']}")


if __name__ == "__main__":
    main()
