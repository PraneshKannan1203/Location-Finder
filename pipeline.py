"""
Unified 3-Pass + Stage 0/4 Head-Office Location Engine
------------------------------------------------------
Used by BOTH the CLI (`pipeline.py`) and the FastAPI Web App (`app.py`).
  - Stage 0 (concurrency=50): Website check (working / blocked / parked / website_down)
  - Stage 0.5:                Business type (B2B / B2C / Services) from the fetched homepage
  - Pass 1  (concurrency=20): httpx fetch + JSON-LD / regex (no AI)
  - Pass 2  (concurrency=4):  Playwright (1 shared Chromium browser) + JSON-LD / regex
  - Pass 3  (concurrency=5):  Gemini Flash (snippet only, skipped if no address-like text) -> Google Places
  - Stage 4 (optional):       Gemini + Google Search grounding (USE_WEB_SEARCH)
  - All job and row state persisted immediately in SQLite (locations.db).
"""

import argparse
import asyncio
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import certifi
import httpx
import pandas as pd

from ai_extractor import QuotaExhaustedError, extract_with_gemini_with_reason
from business_classifier import CLASSIFICATION_KEYS, classify_business, unreachable_result
from config import (
    BROWSER_HEADERS,
    CACHE_TTL_DAYS_DEAD,
    CACHE_TTL_DAYS_FOUND,
    CLASSIFY_BUSINESS,
    DB_PATH,
    MAX_WEB_SEARCH_ROWS,
    PROJECT_DIR,
    SKIP_WEBSITE_CHECK,
    STAGE0_CONCURRENCY,
    USE_PLACES,
    USE_WEB_SEARCH,
    WEB_SEARCH_CONCURRENCY,
    WEB_SEARCH_DELAY_SECONDS,
)
from db import OUTPUT_COLUMNS, LocationDB
from extractors import (
    PINCODE_RE,
    _match_city,
    clean_address_text,
    derive_city_from_pincode,
    derive_state,
    extract_indian_address_regex,
    extract_jsonld,
    extract_legal_name,
    extract_relevant_snippet,
    format_full_address,
    has_junk_text,
    is_city_name,
    looks_like_street_address,
    normalize_city,
    strip_trailing_geo,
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
from website_checker import check_websites_batch

PASS1_CONCURRENCY = 20
PASS2_CONCURRENCY = 4
PASS3_CONCURRENCY = 5


def _finalize_result(res: dict[str, Any], input_name: str) -> dict[str, Any]:
    """
    Clean street-only `address`, build `full_address`, normalize 6-digit pincode,
    derive city/state from pincode, and set status + `needs_review_reason`.
    Never drops a found address to not_found.
    """
    if not res.get("company_name"):
        res["company_name"] = input_name
    raw_addr = res.get("address") or ""
    _, leading_legal = split_leading_legal_name_safe(raw_addr)
    cleaned = clean_address_text(raw_addr)
    ev = res.get("evidence") or ""

    # Pincode: prefer address text, else structured postalCode in evidence
    addr_pin_m = PINCODE_RE.search(cleaned)
    raw_pin = str(res.get("pincode") or "").strip()
    if raw_pin.endswith(".0"):
        raw_pin = raw_pin[:-2]
    pin = addr_pin_m.group(1) if addr_pin_m else raw_pin
    if pin and pin not in cleaned and pin not in ev:
        pin = ""
    res["pincode"] = pin

    # City: derive from pincode lookup, else known Indian city in address
    city = derive_city_from_pincode(pin) or _match_city(cleaned) or normalize_city(res.get("city") or "")
    city = normalize_city(city)
    res["city"] = city

    # State: derive from 2/3-digit pincode prefix first; never use a city name as state
    pin_state = derive_state(pin) if pin else ""
    city_state = derive_state("", city) if city else ""
    raw_state = str(res.get("state") or "").strip()
    if is_city_name(raw_state):
        raw_state = ""

    state = pin_state or city_state or raw_state
    res["state"] = state

    # Strip repeated trailing city/state/India/pincode from street part
    street = strip_trailing_geo(cleaned, city=city, state=state, pincode=pin)
    if not street:
        street = cleaned
    res["address"] = street
    res["full_address"] = format_full_address(street, city=city, state=state, pincode=pin)

    mismatch = False
    if pin_state and city_state and pin_state.lower() != city_state.lower():
        mismatch = True
    elif pin_state and raw_state and pin_state.lower() != raw_state.lower():
        if not ({pin_state.lower(), raw_state.lower()} <= {"delhi", "new delhi"}):
            mismatch = True

    low_conf = res.get("confidence") == "low"
    if not pin or (pin not in raw_addr and pin not in ev):
        res["confidence"] = "low"
        low_conf = True

    # Legal name vs brand name check (e.g. Sri Sri Tattva -> Sriveda Sattva Pvt. Ltd.)
    legal_name = leading_legal or extract_legal_name(f"{raw_addr} {ev}")
    legal_differs = False
    if legal_name and input_name:
        _stop = {"pvt", "ltd", "private", "limited", "llp", "inc", "corp", "india", "foods", "consumer", "products", "the", "and"}
        brand_words = {w.lower() for w in re.split(r"[^A-Za-z0-9]+", input_name) if len(w) >= 3 and w.lower() not in _stop}
        legal_words = {w.lower() for w in re.split(r"[^A-Za-z0-9]+", legal_name) if len(w) >= 3 and w.lower() not in _stop}
        if brand_words and legal_words and not (brand_words & legal_words):
            legal_differs = True
            res["confidence"] = "medium"
            if legal_name.lower() not in ev.lower():
                res["evidence"] = f"Legal name: {legal_name} | {ev}"[:300]

    street_ok = looks_like_street_address(street)
    junk = has_junk_text(street)
    reasons: list[str] = []
    if res.get("source") == "web_search":
        reasons.append("web_search")
    if legal_differs:
        reasons.append("legal_name_differs")
    if mismatch:
        reasons.append("pincode_mismatch")
    if res.get("store_only"):
        reasons.append("store_only")
    if res.get("multiple_locations"):
        reasons.append("multiple_addresses")
    if junk:
        reasons.append("junk_text")
    elif not street_ok:
        reasons.append("non_street_address")
    if not city:
        reasons.append("missing_city")
    if low_conf:
        reasons.append("low_confidence")

    needs_rev = bool(reasons)
    res["legal_name"] = legal_name
    res["status"] = "needs_review" if needs_rev else "found"
    res["needs_review"] = needs_rev
    res["needs_review_reason"] = ", ".join(reasons)
    res["error"] = "pincode mismatch" if mismatch else ""
    return res


def split_leading_legal_name_safe(raw: str) -> tuple[str, str]:
    from extractors import split_leading_legal_name
    return split_leading_legal_name(raw)


def _get_cached(db: LocationDB, domain: str) -> Optional[dict[str, Any]]:
    """
    Domain-cache lookup with expiry: dead-site results are trusted for only a couple of
    days (a site may come back, or the failure may have been a blip); found results for
    longer. Entries saved before business-type existed are treated as a miss so the
    type gets filled in.
    """
    cached = db.get_cached_domain(domain, max_age_days=CACHE_TTL_DAYS_FOUND)
    if cached and cached.get("status") in ("website_down", "parked"):
        cached = db.get_cached_domain(domain, max_age_days=CACHE_TTL_DAYS_DEAD)
    if (
        cached
        and CLASSIFY_BUSINESS
        and cached.get("status") in ("found", "needs_review", "not_found")
        and not cached.get("business_type")
    ):
        return None
    return cached


def _save_and_buffer(
    db: LocationDB,
    sheets_writer: Optional[SheetsWriter],
    row: dict[str, Any],
    data: dict[str, Any],
    increment_attempt: bool = True,
) -> None:
    for k in CLASSIFICATION_KEYS:
        if row.get(k) and not data.get(k):
            data[k] = row[k]
    for k in ("stage0_status", "stage0_reason", "final_url", "http_code"):
        if row.get(k) and not data.get(k):
            data[k] = row[k]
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


def export_job_files(
    db: LocationDB,
    job_id: str,
    out_csv: Optional[Path] = None,
    out_xlsx: Optional[Path] = None,
    out_dead_csv: Optional[Path] = None,
) -> None:
    rows = db.get_all_rows(job_id)
    export_cols = ["input_name", "website", "linkedin_url"] + OUTPUT_COLUMNS
    df = pd.DataFrame(rows)
    for col in export_cols:
        if col not in df.columns:
            df[col] = ""
    out_df = df[export_cols]
    if out_csv is not None:
        out_df.to_csv(out_csv, index=False)
    if out_xlsx is not None:
        out_df.to_excel(out_xlsx, index=False)
    if out_dead_csv is not None:
        dead_df = out_df[out_df["status"].isin(["website_down", "parked"])]
        dead_df.to_csv(out_dead_csv, index=False)


async def run_job(
    job_id: str,
    input_file: Optional[Path] = None,
    db_path: Path = DB_PATH,
    progress_callback: Optional[Callable[[dict[str, Any]], Any]] = None,
    out_csv: Optional[Path] = None,
    out_xlsx: Optional[Path] = None,
    out_dead_csv: Optional[Path] = None,
    use_domain_cache: bool = True,
) -> dict[str, Any]:
    """
    Single reusable extraction engine used by BOTH `pipeline.py` (CLI) and `app.py` (Web API).
    Runs Stage 0 -> Pass 1 -> Pass 2 (1 shared Playwright browser) -> Pass 3 -> Stage 4.
    """
    job_t0 = time.perf_counter()
    db = LocationDB(db_path)
    sheets_writer: Optional[SheetsWriter] = None
    if is_sheets_configured():
        sheets_writer = SheetsWriter(batch_size=50)

    def _emit(stage: str, **extra: Any) -> None:
        if progress_callback is None:
            return
        counts = db.get_job_counts(job_id)
        payload = {"job_id": job_id, "stage": stage, **counts, **extra}
        res = progress_callback(payload)
        if asyncio.iscoroutine(res):
            asyncio.create_task(res)

    timings: dict[str, float] = {
        "stage0_s": 0.0,
        "pass1_s": 0.0,
        "pass2_s": 0.0,
        "pass3_s": 0.0,
        "stage4_s": 0.0,
        "classify_s": 0.0,
    }

    try:
        job_rec = db.get_job(job_id)
        if input_file is not None:
            input_rows = load_input_rows(input_file)
            if not job_rec:
                db.create_job(job_id, input_file.name, str(input_file), len(input_rows))
            inserted = db.upsert_input_rows(input_rows, job_id=job_id)
        else:
            inserted = 0

        todo = db.get_resumable_rows(job_id=job_id)

        uncached_todo: list[dict[str, Any]] = []
        cached_hits = 0
        for row in todo:
            cached = _get_cached(db, domain_of(row["website"])) if use_domain_cache else None
            if cached and cached.get("status") in ("found", "needs_review", "not_found", "website_down", "parked"):
                db.save_result(row["id"], cached, increment_attempt=False)
                cached_hits += 1
            else:
                uncached_todo.append(row)

        print(
            f"[{job_id}] Resumable rows: {len(todo)} (new={inserted}, cached={cached_hits}, to_process={len(uncached_todo)})."
        )

        # ------------------------------------------------------------------
        # STAGE 0: Website Check
        # ------------------------------------------------------------------
        db.update_job(job_id, stage="checking", status="running")
        _emit("checking")
        locate_todo: list[dict[str, Any]] = []
        s0_t0 = time.perf_counter()

        if SKIP_WEBSITE_CHECK:
            print("Stage 0 (website check): skipped (SKIP_WEBSITE_CHECK=true)")
            for row in uncached_todo:
                db.save_stage0_result(row["id"], "working", "skipped", row["website"], 200)
                row["stage0_status"] = "working"
                locate_todo.append(row)
        elif uncached_todo:
            need_s0 = [r for r in uncached_todo if r.get("stage0_status") not in ("working", "blocked")]
            already_s0 = [r for r in uncached_todo if r.get("stage0_status") in ("working", "blocked")]
            locate_todo.extend(already_s0)

            if need_s0:
                row_by_url = {r["website"]: r for r in need_s0}

                def _on_s0(chk) -> None:
                    row = row_by_url.get(chk.input_url)
                    if not row:
                        return
                    dom = domain_of(row["website"])
                    if chk.homepage_html:
                        db.set_homepage_cache(dom, chk.final_url or row["website"], chk.homepage_html)
                    if chk.should_locate:
                        db.save_stage0_result(
                            row["id"], chk.stage0_status, chk.stage0_reason, chk.final_url, chk.http_code
                        )
                        row["stage0_status"] = chk.stage0_status
                        row["stage0_reason"] = chk.stage0_reason
                        row["final_url"] = chk.final_url
                        row["http_code"] = chk.http_code
                    else:
                        final_st = "parked" if chk.stage0_status == "parked" else "website_down"
                        db.save_stage0_result(
                            row["id"], chk.stage0_status, chk.stage0_reason, chk.final_url, chk.http_code,
                            final_row_status=final_st,
                        )
                        dead = {
                            "company_name": row["input_name"],
                            "status": final_st,
                            "error": chk.stage0_reason,
                            "stage0_status": chk.stage0_status,
                            "stage0_reason": chk.stage0_reason,
                            "final_url": chk.final_url,
                            "http_code": chk.http_code,
                            "needs_review": False,
                            **unreachable_result(f"website not working ({chk.stage0_reason})"),
                        }
                        db.save_classification(row["id"], dead)
                        db.set_cached_domain(dom, dead)
                        if sheets_writer is not None:
                            sheets_writer.add_row(row["website"], dead, False)
                    _emit("checking")

                s0_results = await check_websites_batch(
                    [r["website"] for r in need_s0],
                    concurrency=STAGE0_CONCURRENCY,
                    on_checked=_on_s0,
                )
                for row, chk in zip(need_s0, s0_results):
                    if chk.should_locate:
                        locate_todo.append(row)

        timings["stage0_s"] = round(time.perf_counter() - s0_t0, 2)
        print(f"Stage 0 (website check): {len(uncached_todo)} handled in {timings['stage0_s']:.1f}s")

        # ------------------------------------------------------------------
        # STAGE 0.5: Business type (B2B / B2C / Services), from the cached homepage
        # ------------------------------------------------------------------
        async def _ensure_classified(row: dict[str, Any], pages: list[tuple[str, str]]) -> None:
            """Classify a row once. No-op if it already has a real answer."""
            if not CLASSIFY_BUSINESS:
                return
            if row.get("business_type") and row.get("business_type_method") != "no_content":
                return
            result = await classify_business(pages)
            db.save_classification(row["id"], result)
            row.update(result)

        cls_t0 = time.perf_counter()
        if CLASSIFY_BUSINESS and locate_todo:
            db.update_job(job_id, stage="classifying")
            _emit("classifying")

            async def _classify_from_homepage(row: dict[str, Any]) -> None:
                hp = db.get_homepage_cache(domain_of(row["website"]))
                if hp:  # blocked sites have no homepage yet: they are classified after Pass 1 / 2
                    await _ensure_classified(row, [hp])

            await asyncio.gather(*(_classify_from_homepage(r) for r in locate_todo))
            timings["classify_s"] = round(time.perf_counter() - cls_t0, 2)
            done = sum(1 for r in locate_todo if r.get("business_type"))
            print(f"Stage 0.5 (business type): classified {done}/{len(locate_todo)} in {timings['classify_s']:.1f}s")

        # ------------------------------------------------------------------
        # STAGE 1-3: Locating
        # ------------------------------------------------------------------
        db.update_job(job_id, stage="locating", locating_total=len(locate_todo))
        _emit("locating", locating_total=len(locate_todo))

        domain_sems: dict[str, asyncio.Semaphore] = {}

        def _dom_sem(url: str) -> asyncio.Semaphore:
            d = domain_of(url)
            if d not in domain_sems:
                domain_sems[d] = asyncio.Semaphore(1)
            return domain_sems[d]

        pages_by_id: dict[int, list[tuple[str, str]]] = {}
        unresolved: list[dict[str, Any]] = []

        # PASS 1: httpx + JSON-LD / regex (concurrency 20)
        p1_t0 = time.perf_counter()
        p1_sem = asyncio.Semaphore(PASS1_CONCURRENCY)
        p1_solved = 0

        async def _pass1(row: dict[str, Any], client: httpx.AsyncClient) -> None:
            nonlocal p1_solved
            async with p1_sem, _dom_sem(row["website"]):
                db.mark_processing(row["id"])
                if row.get("stage0_status") == "blocked":
                    unresolved.append(row)
                    return
                cached_hp = db.get_homepage_cache(domain_of(row["website"]))
                pages = await fetch_pages_httpx(row["website"], client, cached_homepage=cached_hp)
                if pages:
                    pages_by_id[row["id"]] = pages
                    await _ensure_classified(row, pages)
                    res = extract_jsonld(pages) or extract_indian_address_regex(pages)
                    if res:
                        final = _finalize_result(res, row["input_name"])
                        _save_and_buffer(db, sheets_writer, row, final)
                        p1_solved += 1
                        _emit("locating", locating_total=len(locate_todo))
                        return
                unresolved.append(row)

        async with httpx.AsyncClient(
            headers=BROWSER_HEADERS, follow_redirects=True, verify=certifi.where(), timeout=httpx.Timeout(10.0)
        ) as http_client:
            await asyncio.gather(*(_pass1(r, http_client) for r in locate_todo))

        timings["pass1_s"] = round(time.perf_counter() - p1_t0, 2)
        p1_avg = timings["pass1_s"] / len(locate_todo) if locate_todo else 0.0
        print(f"Pass 1 (httpx + code): solved {p1_solved}/{len(locate_todo)} in {timings['pass1_s']:.1f}s (avg {p1_avg:.2f}s/row)")

        # PASS 2: Playwright (concurrency 4, ONE shared browser)
        # Runs for rows with no pages at all (blocked / unreachable by plain HTTP) AND for rows whose
        # plain-HTTP pages show no address signal, which usually means the contact details are
        # rendered by JavaScript.
        p2_t0 = time.perf_counter()

        def _needs_browser(r: dict[str, Any]) -> bool:
            pgs = pages_by_id.get(r["id"])
            if not pgs:
                return True
            snippet, _ = extract_relevant_snippet(pgs)
            return not PINCODE_RE.search(snippet)

        p2_input = [r for r in unresolved if _needs_browser(r)]
        p2_ids = {r["id"] for r in p2_input}
        p2_still_unresolved = [r for r in unresolved if r["id"] not in p2_ids]
        p2_done: set[int] = set()
        p2_solved = 0

        if p2_input:
            try:
                from playwright.async_api import async_playwright

                p2_sem = asyncio.Semaphore(PASS2_CONCURRENCY)
                async with async_playwright() as p:
                    browser = await p.chromium.launch(headless=True)

                    async def _pass2(row: dict[str, Any]) -> None:
                        nonlocal p2_solved
                        async with p2_sem, _dom_sem(row["website"]):
                            pages = await fetch_pages_playwright_with_browser(browser, row["final_url"] or row["website"])
                            p2_done.add(row["id"])
                            if pages:
                                # Rendered pages first, then whatever plain HTTP already fetched.
                                seen_urls = {u for u, _ in pages}
                                pages = pages + [pg for pg in pages_by_id.get(row["id"], []) if pg[0] not in seen_urls]
                                pages_by_id[row["id"]] = pages
                                await _ensure_classified(row, pages)
                                res = extract_jsonld(pages) or extract_indian_address_regex(pages)
                                if res:
                                    res["source"] = "playwright"
                                    final = _finalize_result(res, row["input_name"])
                                    _save_and_buffer(db, sheets_writer, row, final)
                                    p2_solved += 1
                                    _emit("locating", locating_total=len(locate_todo))
                                    return
                            p2_still_unresolved.append(row)

                    await asyncio.gather(*(_pass2(r) for r in p2_input))
                    await browser.close()
            except Exception as exc:  # noqa: BLE001 - missing Chromium must not kill the whole job
                print(
                    f"Pass 2 (Playwright) unavailable: {type(exc).__name__}: {str(exc)[:160]}. "
                    "Run `playwright install chromium`. Remaining rows continue to Pass 3."
                )
            # Anything Pass 2 did not get to (e.g. browser failed to start) still goes to Pass 3.
            p2_still_unresolved.extend(r for r in p2_input if r["id"] not in p2_done)

        timings["pass2_s"] = round(time.perf_counter() - p2_t0, 2)
        p2_avg = timings["pass2_s"] / len(p2_input) if p2_input else 0.0
        print(f"Pass 2 (Playwright):   solved {p2_solved}/{len(p2_input)} in {timings['pass2_s']:.1f}s (avg {p2_avg:.2f}s/row)")

        # PASS 3: Gemini (snippet only) + Google Places (concurrency 5)
        p3_t0 = time.perf_counter()
        p3_sem = asyncio.Semaphore(PASS3_CONCURRENCY)
        p3_solved = 0

        async def _pass3(row: dict[str, Any], client: httpx.AsyncClient) -> None:
            nonlocal p3_solved
            async with p3_sem, _dom_sem(row["website"]):
                pages = pages_by_id.get(row["id"], [])
                await _ensure_classified(row, pages)
                res = None
                ai_reason = "no_pages"
                if pages:
                    snippet, primary_url = extract_relevant_snippet(pages)
                    try:
                        res, ai_reason = await extract_with_gemini_with_reason(snippet, primary_url)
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
                        _emit("locating", locating_total=len(locate_todo))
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
                            "needs_review_reason": "not_found",
                            "error": f"Stage 1-3 unresolved ({ai_reason})"[:200],
                        },
                    )
                _emit("locating", locating_total=len(locate_todo))

        async with httpx.AsyncClient(
            headers=BROWSER_HEADERS, follow_redirects=True, verify=certifi.where(), timeout=httpx.Timeout(10.0)
        ) as http_client:
            await asyncio.gather(*(_pass3(r, http_client) for r in p2_still_unresolved))

        timings["pass3_s"] = round(time.perf_counter() - p3_t0, 2)
        p3_avg = timings["pass3_s"] / len(p2_still_unresolved) if p2_still_unresolved else 0.0
        print(f"Pass 3 (AI + Places):  solved {p3_solved}/{len(p2_still_unresolved)} in {timings['pass3_s']:.1f}s (avg {p3_avg:.2f}s/row)")

        # STAGE 4: Last-resort Web Search
        if USE_WEB_SEARCH:
            ws_candidates = [
                r for r in db.get_all_rows(job_id)
                if r.get("status") == "not_found"
            ][:MAX_WEB_SEARCH_ROWS]
            print(f"{len(ws_candidates)} rows will use web search (estimated {len(ws_candidates)} queries)")

            if ws_candidates:
                ws_t0 = time.perf_counter()
                ws_sem = asyncio.Semaphore(WEB_SEARCH_CONCURRENCY)
                ws_solved = 0
                ws_rejected = 0
                ws_review = 0
                printed_first_429 = False

                async def _pass_ws(row: dict[str, Any]) -> None:
                    nonlocal ws_solved, ws_rejected, ws_review, printed_first_429
                    dom = domain_of(row["website"])
                    cached = db.get_cached_domain(dom) if use_domain_cache else None
                    if cached and cached.get("source") == "web_search":
                        _save_and_buffer(db, sheets_writer, row, cached, increment_attempt=False)
                        ws_solved += 1
                        ws_review += 1
                        return

                    async with ws_sem, _dom_sem(row["website"]):
                        try:
                            res, reason = await search_company_web(row["input_name"] or "", dom)
                        except QuotaExhaustedError as qe:
                            if not printed_first_429:
                                printed_first_429 = True
                                print(f"\n[Stage 4 FIRST 429 FULL ERROR] {row['input_name']} ({dom}):\n{qe}\n")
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
                            if WEB_SEARCH_DELAY_SECONDS > 0:
                                await asyncio.sleep(WEB_SEARCH_DELAY_SECONDS)
                            return

                        if WEB_SEARCH_DELAY_SECONDS > 0:
                            await asyncio.sleep(WEB_SEARCH_DELAY_SECONDS)

                        if res:
                            final = _finalize_result(res, row["input_name"])
                            _save_and_buffer(db, sheets_writer, row, final)
                            ws_solved += 1
                            if final.get("needs_review"):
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
                                    "needs_review_reason": "not_found",
                                    "error": f"web_search: {reason}"[:200],
                                },
                            )

                await asyncio.gather(*(_pass_ws(r) for r in ws_candidates))
                timings["stage4_s"] = round(time.perf_counter() - ws_t0, 2)
                ws_avg = timings["stage4_s"] / len(ws_candidates)
                print(
                    f"Pass 4 (web_search):   attempted={len(ws_candidates)}, solved={ws_solved}, "
                    f"rejected={ws_rejected}, sent_to_review={ws_review}, avg={ws_avg:.2f}s/row"
                )

        if sheets_writer is not None:
            sheets_writer.flush()

        export_job_files(
            db,
            job_id=job_id,
            out_csv=out_csv,
            out_xlsx=out_xlsx,
            out_dead_csv=out_dead_csv,
        )

        total_elapsed = round(time.perf_counter() - job_t0, 2)
        db.update_job(
            job_id,
            stage="completed",
            status="done",
            result_path=str(out_xlsx) if out_xlsx else "",
            csv_path=str(out_csv) if out_csv else "",
            dead_links_path=str(out_dead_csv) if out_dead_csv else "",
            sheet_url=sheets_writer.sheet_url if sheets_writer else "",
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        _emit("completed", locating_total=len(locate_todo))

        summary = db.summary_counts(job_id)
        summary["total_elapsed_s"] = total_elapsed
        summary["timings"] = timings
        print(f"\nTotal time: {total_elapsed:.1f}s")
        return summary
    except Exception as exc:
        db.update_job(
            job_id,
            stage="error",
            status="error",
            error_message=str(exc)[:300],
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        raise
    finally:
        db.close()


async def run_pipeline(
    input_file: Path, db_path: Path = DB_PATH, out_csv: Path | None = None
) -> dict[str, Any]:
    """CLI wrapper around run_job()."""
    csv_path = out_csv or (PROJECT_DIR / "results.csv")
    return await run_job(
        job_id="cli",
        input_file=input_file,
        db_path=db_path,
        out_csv=csv_path,
    )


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
