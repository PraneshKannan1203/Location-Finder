"""
Company Location Finder — FastAPI Backend
-----------------------------------------
Thin web wrapper around the unified extraction engine (`pipeline.run_job`)
with full SQLite persistence (`db.LocationDB`).
"""

import asyncio
import hashlib
import io
import json
import os
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

import aiofiles
import pandas as pd
from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

from config import DATA_DIR, DB_PATH
from db import LocationDB
from extractors import clean_address_text, format_full_address, strip_trailing_geo
from pipeline import load_input_rows, run_job

_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)

UPLOAD_DIR = DATA_DIR / "uploads"
RESULTS_DIR = DATA_DIR / "results"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

WEB_DB_PATH = DB_PATH

MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "20"))
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
APP_PASSWORD = os.getenv("APP_PASSWORD", "").strip()
APP_EMAIL = os.getenv("APP_EMAIL", "").strip().lower()
RESTRICT_LOGIN = os.getenv("RESTRICT_LOGIN", "false").strip().lower() in ("1", "true", "yes")

_TOKEN = hashlib.sha256(f"clf-{APP_PASSWORD or 'open'}".encode()).hexdigest()

# In-memory cache only for live progress subscribers and per-stage timings
JOB_TIMINGS: dict[str, dict[str, Any]] = {}
SUBSCRIBERS: dict[str, list[asyncio.Queue]] = {}

app = FastAPI(title="Company Location Finder", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
security = HTTPBearer(auto_error=False)


def _db() -> LocationDB:
    return LocationDB(WEB_DB_PATH)


@app.on_event("startup")
def on_startup() -> None:
    if RESTRICT_LOGIN and (not APP_EMAIL or not APP_PASSWORD):
        raise RuntimeError("APP_EMAIL and APP_PASSWORD are required when RESTRICT_LOGIN=true")
    if not RESTRICT_LOGIN:
        print(
            "\n[SECURITY WARNING] Login is not restricted. "
            "Set RESTRICT_LOGIN=true and APP_PASSWORD before exposing this service externally.\n"
        )
    db = _db()
    try:
        interrupted = db.mark_interrupted_jobs()
        if interrupted:
            print(f"[STARTUP] Marked interrupted job(s) from previous run: {interrupted}")
    finally:
        db.close()


def require_auth(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)):
    if not credentials or credentials.credentials != _TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing token")
    return True


def _build_job_payload(db: LocationDB, job_id: str) -> dict[str, Any]:
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    counts = db.get_job_counts(job_id)
    return {
        "job_id": job["job_id"],
        "filename": job["filename"],
        "total": counts["total"] or job["total_rows"],
        "checked": counts["checked"],
        "working": counts["working"],
        "down": counts["down"],
        "website_down": counts["website_down"],
        "parked": counts["parked"],
        "locating_total": job.get("locating_total") or counts["working"],
        "located": counts["located"],
        "processed": counts["processed"],
        "found": counts["found"],
        "not_found": counts["not_found"],
        "needs_review": counts["needs_review"],
        "error": counts["error"],
        "pending": counts["pending"],
        "stage": job["stage"],
        "status": job["status"],
        "error_message": job["error_message"],
        "sheet_url": job["sheet_url"] or None,
        "created_at": job["created_at"],
        "finished_at": job["finished_at"],
        "timings": JOB_TIMINGS.get(job_id),
    }


def _push_sse(job_id: str, payload: dict[str, Any]) -> None:
    for q in SUBSCRIBERS.get(job_id, []):
        q.put_nowait(payload)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

@app.post("/api/login")
async def login(request: Request):
    body = await request.json()
    email = str(body.get("email", "")).strip()
    password = str(body.get("password", "")).strip()
    if not email or not password:
        raise HTTPException(status_code=400, detail="Please enter your email and password")
    if RESTRICT_LOGIN:
        if APP_EMAIL and email.lower() != APP_EMAIL:
            raise HTTPException(status_code=401, detail="Invalid email or password")
        if APP_PASSWORD and password != APP_PASSWORD:
            raise HTTPException(status_code=401, detail="Invalid email or password")
    return {"token": _TOKEN, "email": email}


# ---------------------------------------------------------------------------
# Upload & Job Runner
# ---------------------------------------------------------------------------

@app.post("/api/upload")
async def upload_file(file: UploadFile, _: bool = Depends(require_auth)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Upload a CSV or Excel file.",
        )

    contents = await file.read(MAX_FILE_BYTES + 1)
    if len(contents) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(contents) // (1024*1024)} MB). Max is {MAX_FILE_MB} MB.",
        )

    try:
        df = pd.read_csv(io.BytesIO(contents)) if suffix == ".csv" else pd.read_excel(io.BytesIO(contents))
        if len(df) == 0:
            raise HTTPException(status_code=400, detail="The file has no data rows.")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read file: {e}")

    job_id = str(uuid.uuid4())[:8]
    save_path = UPLOAD_DIR / f"{job_id}{suffix}"
    async with aiofiles.open(save_path, "wb") as f:
        await f.write(contents)

    input_rows = load_input_rows(save_path)
    db = _db()
    try:
        db.create_job(job_id, file.filename or "upload", str(save_path), len(input_rows))
        db.upsert_input_rows(input_rows, job_id=job_id)
    finally:
        db.close()

    return {"job_id": job_id, "filename": file.filename, "total_rows": len(input_rows)}


async def _run_job_bg(job_id: str) -> None:
    result_path = RESULTS_DIR / f"{job_id}_results.xlsx"
    csv_path = RESULTS_DIR / f"{job_id}_results.csv"
    dead_path = RESULTS_DIR / f"{job_id}_dead_links.csv"
    main_loop = asyncio.get_running_loop()

    def _on_progress(payload: dict[str, Any]) -> None:
        main_loop.call_soon_threadsafe(_push_sse, job_id, payload)

    def _run_sync() -> dict[str, Any]:
        return asyncio.run(
            run_job(
                job_id=job_id,
                input_file=None,
                db_path=WEB_DB_PATH,
                progress_callback=_on_progress,
                out_csv=csv_path,
                out_xlsx=result_path,
                out_dead_csv=dead_path,
            )
        )

    try:
        summary = await asyncio.to_thread(_run_sync)
        JOB_TIMINGS[job_id] = summary.get("timings", {})
        JOB_TIMINGS[job_id]["total_elapsed_s"] = summary.get("total_elapsed_s", 0.0)
    except Exception as exc:
        main_loop.call_soon_threadsafe(
            _push_sse, job_id, {"job_id": job_id, "type": "error", "error_message": str(exc)[:300]}
        )


@app.post("/api/jobs/{job_id}/start")
async def start_job(job_id: str, background_tasks: BackgroundTasks, _: bool = Depends(require_auth)):
    db = _db()
    try:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] not in ("queued", "interrupted"):
            raise HTTPException(status_code=409, detail=f"Job is already {job['status']}")
        db.update_job(job_id, stage="checking", status="running")
    finally:
        db.close()
    background_tasks.add_task(_run_job_bg, job_id)
    return {"job_id": job_id, "status": "running"}


@app.post("/api/jobs/{job_id}/resume")
async def resume_job(job_id: str, background_tasks: BackgroundTasks, _: bool = Depends(require_auth)):
    db = _db()
    try:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] == "running":
            return {"job_id": job_id, "status": "running", "message": "Already running"}
        resumable = db.get_resumable_rows(job_id)
        db.update_job(job_id, stage="checking", status="running")
    finally:
        db.close()
    background_tasks.add_task(_run_job_bg, job_id)
    return {"job_id": job_id, "status": "running", "resumable_rows": len(resumable)}


@app.get("/api/jobs")
async def list_jobs(_: bool = Depends(require_auth)):
    db = _db()
    try:
        return {"jobs": db.list_jobs(limit=20)}
    finally:
        db.close()


@app.get("/api/jobs/{job_id}/stream")
async def stream_progress(job_id: str, request: Request, _: bool = Depends(require_auth)):
    db = _db()
    try:
        initial = _build_job_payload(db, job_id)
    finally:
        db.close()

    async def event_generator() -> AsyncGenerator[str, None]:
        yield f"data: {json.dumps({'type': 'status', **initial})}\n\n"
        if initial["status"] in ("done", "error"):
            return
        q: asyncio.Queue = asyncio.Queue()
        SUBSCRIBERS.setdefault(job_id, []).append(q)
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(q.get(), timeout=25.0)
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("stage") in ("completed", "error"):
                        break
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
        finally:
            SUBSCRIBERS.get(job_id, []).remove(q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/jobs/{job_id}/status")
async def get_status(job_id: str, _: bool = Depends(require_auth)):
    db = _db()
    try:
        return _build_job_payload(db, job_id)
    finally:
        db.close()


@app.get("/api/jobs/{job_id}/results")
async def get_results(job_id: str, _: bool = Depends(require_auth)):
    db = _db()
    try:
        if not db.get_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found")
        rows = db.get_all_rows(job_id)
        formatted = []
        for idx, r in enumerate(rows):
            formatted.append({
                "index": idx,
                "id": r["id"],
                "website": r["website"],
                "company_name": r.get("company_name") or r.get("input_name") or "",
                "address": r.get("address") or "",
                "full_address": r.get("full_address") or r.get("address") or "",
                "city": r.get("city") or "",
                "state": r.get("state") or "",
                "pincode": str(r.get("pincode") or ""),
                "source": r.get("source") or "",
                "source_url": r.get("source_url") or "",
                "evidence": r.get("evidence") or "",
                "confidence": r.get("confidence") or "",
                "status": r.get("status") or "pending",
                "needs_review_reason": r.get("needs_review_reason") or "",
                "error": r.get("error") or "",
                "stage0_status": r.get("stage0_status") or "",
                "stage0_reason": r.get("stage0_reason") or "",
                "business_type": r.get("business_type") or "",
                "business_type_confidence": r.get("business_type_confidence") or "",
                "business_type_evidence": r.get("business_type_evidence") or "",
                "business_type_method": r.get("business_type_method") or "",
                "search_queries": r.get("search_queries") or "",
                "source_links": r.get("source_links") or "",
                "needs_review": bool(r.get("needs_review")),
            })
        return {"job_id": job_id, "results": formatted}
    finally:
        db.close()


@app.post("/api/jobs/{job_id}/results/{row_index}/review")
async def review_result(job_id: str, row_index: int, request: Request, _: bool = Depends(require_auth)):
    body = await request.json()
    db = _db()
    try:
        rows = db.get_all_rows(job_id)
        if row_index < 0 or row_index >= len(rows):
            raise HTTPException(status_code=404, detail="Row not found")
        target = rows[row_index]
        city = str(body.get("city", target.get("city") or "")).strip()
        pincode = str(body.get("pincode", target.get("pincode") or "")).strip()
        state = str(target.get("state") or "").strip()
        raw_addr = str(body.get("address", target.get("address") or "")).strip()
        street = strip_trailing_geo(clean_address_text(raw_addr), city=city, state=state, pincode=pincode) or raw_addr
        full_addr = format_full_address(street, city=city, state=state, pincode=pincode)

        updated = db.update_row_review(target["id"], street, full_addr, city, pincode)
        job_payload = _build_job_payload(db, job_id)
        return {
            "ok": True,
            "row": {
                "index": row_index,
                "id": updated["id"],
                "website": updated["website"],
                "company_name": updated.get("company_name") or "",
                "address": updated.get("address") or "",
                "full_address": updated.get("full_address") or "",
                "city": updated.get("city") or "",
                "state": updated.get("state") or "",
                "pincode": str(updated.get("pincode") or ""),
                "source": updated.get("source") or "",
                "source_url": updated.get("source_url") or "",
                "evidence": updated.get("evidence") or "",
                "status": updated.get("status") or "found",
                "needs_review_reason": "",
                "needs_review": False,
            },
            "job": job_payload,
        }
    finally:
        db.close()


@app.post("/api/jobs/{job_id}/retry-waiting")
async def retry_waiting_rows(job_id: str, background_tasks: BackgroundTasks, _: bool = Depends(require_auth)):
    return await resume_job(job_id, background_tasks, True)


@app.get("/api/jobs/{job_id}/download-dead-links")
async def download_dead_links(job_id: str, _: bool = Depends(require_auth)):
    db = _db()
    try:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] != "done":
            raise HTTPException(status_code=409, detail="Results not ready yet")
        dead_path = Path(job["dead_links_path"]) if job.get("dead_links_path") else (RESULTS_DIR / f"{job_id}_dead_links.csv")
        if not dead_path.exists():
            raise HTTPException(status_code=404, detail="Dead links file not found")
        return FileResponse(
            path=str(dead_path),
            filename=f"dead_links_{job_id}.csv",
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="dead_links_{job_id}.csv"'},
        )
    finally:
        db.close()


@app.get("/api/jobs/{job_id}/download")
async def download_results(job_id: str, format: str = "xlsx", dead_links: bool = False, _: bool = Depends(require_auth)):
    if dead_links:
        return await download_dead_links(job_id, True)
    db = _db()
    try:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] != "done":
            raise HTTPException(status_code=409, detail="Results not ready yet")

        fmt = format.lower()
        if fmt == "csv":
            csv_path = Path(job["csv_path"]) if job.get("csv_path") else (RESULTS_DIR / f"{job_id}_results.csv")
            if not csv_path.exists():
                raise HTTPException(status_code=404, detail="CSV file not found")
            return FileResponse(
                path=str(csv_path),
                filename=f"locations_{job_id}.csv",
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="locations_{job_id}.csv"'},
            )

        xlsx_path = Path(job["result_path"]) if job.get("result_path") else (RESULTS_DIR / f"{job_id}_results.xlsx")
        if not xlsx_path.exists():
            raise HTTPException(status_code=404, detail="Excel file not found")
        return FileResponse(
            path=str(xlsx_path),
            filename=f"locations_{job_id}.xlsx",
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="locations_{job_id}.xlsx"'},
        )
    finally:
        db.close()


app.mount("/", StaticFiles(directory=str(Path(__file__).parent / "static"), html=True), name="static")
