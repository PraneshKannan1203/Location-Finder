"""
Company Location Finder — FastAPI Backend
-----------------------------------------
Endpoints:
  POST  /api/login            → returns a session token
  POST  /api/upload           → validates + saves uploaded file, returns job_id
  POST  /api/jobs/{id}/start  → kicks off background extraction
  GET   /api/jobs/{id}/stream → Server-Sent Events live progress
  GET   /api/jobs/{id}/status → one-shot JSON status (polling fallback)
  GET   /api/jobs/{id}/download → download the finished result Excel

Auth: simple bearer token derived from APP_PASSWORD in .env.
"""

import asyncio
import hashlib
import io
import json
import os
import secrets
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

import aiofiles
import pandas as pd
from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)

UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "20"))
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
APP_PASSWORD = os.getenv("APP_PASSWORD", "changeme")
APP_EMAIL = os.getenv("APP_EMAIL", "").strip().lower()

# Derive a stable token from the password so it survives server restarts.
# (For a real app use OAuth / JWT; this is kept simple per the brief.)
_TOKEN = hashlib.sha256(f"clf-{APP_PASSWORD}".encode()).hexdigest()

# ---------------------------------------------------------------------------
# In-memory job store (good enough for < 50 concurrent users)
# ---------------------------------------------------------------------------

class Job:
    def __init__(self, job_id: str, filename: str, file_path: Path, total: int):
        self.job_id = job_id
        self.filename = filename
        self.file_path = file_path
        self.total = total
        self.processed = 0
        self.found = 0
        self.not_found = 0
        self.needs_review = 0
        self.error = 0
        self.pending = total
        self.status = "queued"      # queued | running | done | error
        self.error_message = ""
        self.result_path: Optional[Path] = None
        self.csv_path: Optional[Path] = None
        self.sheet_url: Optional[str] = None
        self.results: list[dict[str, Any]] = []
        self.created_at = datetime.utcnow().isoformat()
        self.finished_at: Optional[str] = None
        # Queue for SSE events; each subscriber gets their own asyncio.Queue
        self._subscribers: list[asyncio.Queue] = []

    def push_event(self, data: dict):
        """Broadcast a progress event to all SSE subscribers."""
        for q in self._subscribers:
            q.put_nowait(data)

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue):
        self._subscribers.discard(q) if hasattr(self._subscribers, "discard") else None
        try:
            self._subscribers.remove(q)
        except ValueError:
            pass

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "filename": self.filename,
            "total": self.total,
            "processed": self.processed,
            "found": self.found,
            "not_found": self.not_found,
            "needs_review": self.needs_review,
            "error": self.error,
            "pending": self.pending,
            "status": self.status,
            "error_message": self.error_message,
            "sheet_url": self.sheet_url,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


JOBS: dict[str, Job] = {}

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="Company Location Finder", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBearer(auto_error=False)


def require_auth(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)):
    """Validate bearer token from the Authorization header."""
    if not credentials or credentials.credentials != _TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing token")
    return True


# ---------------------------------------------------------------------------
# Auth endpoint
# ---------------------------------------------------------------------------

@app.post("/api/login")
async def login(request: Request):
    body = await request.json()
    email = str(body.get("email", "")).strip().lower()
    password = body.get("password", "")
    if not email or "@" not in email:
        raise HTTPException(status_code=400, detail="Please enter a valid email address")
    if APP_EMAIL and email != APP_EMAIL:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    if password != APP_PASSWORD:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return {"token": _TOKEN, "email": email}


# ---------------------------------------------------------------------------
# Upload endpoint
# ---------------------------------------------------------------------------

@app.post("/api/upload")
async def upload_file(file: UploadFile, _: bool = Depends(require_auth)):
    # Validate extension
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Upload a CSV or Excel file.",
        )

    # Read and validate size
    contents = await file.read()
    if len(contents) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(contents) // (1024*1024)} MB). Max is {MAX_FILE_MB} MB.",
        )

    # Count rows to give the UI a total
    try:
        if suffix == ".csv":
            df = pd.read_csv(io.BytesIO(contents))
        else:
            df = pd.read_excel(io.BytesIO(contents))
        total_rows = len(df)
        if total_rows == 0:
            raise HTTPException(status_code=400, detail="The file has no data rows.")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read file: {e}")

    # Save to disk
    job_id = str(uuid.uuid4())[:8]
    save_path = UPLOAD_DIR / f"{job_id}{suffix}"
    async with aiofiles.open(save_path, "wb") as f:
        await f.write(contents)

    job = Job(job_id=job_id, filename=file.filename or "upload", file_path=save_path, total=total_rows)
    JOBS[job_id] = job
    return {"job_id": job_id, "filename": file.filename, "total_rows": total_rows}


# ---------------------------------------------------------------------------
# Start extraction job
# ---------------------------------------------------------------------------

async def run_extraction(job: Job):
    """Background coroutine: runs the 5-step pipeline and pushes progress events."""
    job.status = "running"
    job.push_event({"type": "started", **job.to_dict()})

    try:
        import httpx
        from datetime import timezone
        from ai_extractor import QuotaExhaustedError, extract_with_gemini
        from config import BROWSER_HEADERS, CONCURRENCY, HTTP_TIMEOUT, USE_PLACES
        from extractors import (
            extract_indian_address_regex,
            extract_jsonld,
            extract_relevant_snippet,
        )
        from fetcher import fetch_pages_httpx, fetch_pages_playwright, normalize_url
        from places import lookup_google_places
        from sheets import DomainCache, SheetsWriter, is_sheets_configured

        suffix = job.file_path.suffix.lower()
        df = (
            pd.read_csv(job.file_path)
            if suffix == ".csv"
            else pd.read_excel(job.file_path)
        )

        name_col = next(
            (c for c in df.columns if "name" in str(c).lower() or "brand" in str(c).lower()),
            df.columns[0],
        )
        web_col = next(
            (c for c in df.columns if any(k in str(c).lower() for k in ("website", "url", "link", "site", "domain"))),
            df.columns[1] if len(df.columns) > 1 else df.columns[0],
        )

        urls = [normalize_url(v) for v in df[web_col]]
        names = [str(v).strip() if pd.notna(v) else "" for v in df[name_col]]
        valid_pairs = [(u, n) for u, n in zip(urls, names) if u]

        cache = DomainCache()
        sheets_writer: Optional[SheetsWriter] = None
        if is_sheets_configured():
            sheets_writer = SheetsWriter()
            job.sheet_url = sheets_writer.sheet_url

        job.total = len(valid_pairs)
        job.pending = len(valid_pairs)
        job.processed = 0
        job.push_event({"type": "progress", **job.to_dict()})

        sem = asyncio.Semaphore(CONCURRENCY)

        async def process_one(url: str, input_name: str) -> dict:
            async with sem:
                res: dict[str, Any] = {
                    "company_name": input_name,
                    "address": "",
                    "city": "",
                    "state": "",
                    "country": "",
                    "pincode": "",
                    "multiple_locations": False,
                    "source": "",
                    "source_url": "",
                    "evidence": "",
                    "confidence": "",
                    "status": "not_found",
                    "error": "",
                    "needs_review": False,
                    "processed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                }
                try:
                    pages = await fetch_pages_httpx(url, http_client)
                    used_playwright = False
                    if not pages:
                        pages = await fetch_pages_playwright(url)
                        if pages:
                            used_playwright = True

                    extracted = None
                    if pages:
                        extracted = extract_jsonld(pages)
                        if extracted and used_playwright:
                            extracted["source"] = "playwright"
                        if not extracted:
                            extracted = extract_indian_address_regex(pages)
                            if extracted and used_playwright:
                                extracted["source"] = "playwright"
                        if not extracted:
                            snippet, primary_url = extract_relevant_snippet(pages)
                            try:
                                extracted = await extract_with_gemini(snippet, primary_url)
                            except QuotaExhaustedError as qe:
                                res["status"] = "pending"
                                res["error"] = f"429/quota deferred: {qe}"[:200]
                                return res

                    if not extracted and USE_PLACES:
                        extracted = await lookup_google_places(http_client, input_name, url)

                    if extracted:
                        res.update(extracted)
                        if not res.get("company_name"):
                            res["company_name"] = input_name
                        is_review = (
                            res.get("confidence") == "low"
                            or bool(res.get("multiple_locations"))
                        )
                        res["status"] = "needs_review" if is_review else "found"
                        res["needs_review"] = is_review
                    else:
                        res["status"] = "not_found"
                        res["needs_review"] = True
                except Exception as exc:
                    res["status"] = "error"
                    res["error"] = f"{type(exc).__name__}: {exc}"[:200]
                    res["needs_review"] = True
                return res

        async def tracked_process(url: str, input_name: str) -> dict:
            result = await process_one(url, input_name)
            st = result.get("status", "error")
            job.processed += 1
            job.pending = max(0, job.total - job.processed)
            if st == "found":
                job.found += 1
            elif st == "needs_review":
                job.needs_review += 1
            elif st == "not_found":
                job.not_found += 1
            elif st == "pending":
                job.pending += 1
            else:
                job.error += 1

            if sheets_writer is not None:
                sheets_writer.add_row(url, result, bool(result.get("needs_review")))
            job.results.append({
                "index": len(job.results),
                "website": url,
                "company_name": result.get("company_name") or input_name,
                "address": result.get("address") or "",
                "city": result.get("city") or "",
                "state": result.get("state") or "",
                "pincode": str(result.get("pincode") or ""),
                "source": result.get("source") or "",
                "source_url": result.get("source_url") or "",
                "evidence": result.get("evidence") or "",
                "confidence": result.get("confidence") or "",
                "status": st,
                "error": result.get("error") or "",
                "needs_review": bool(result.get("needs_review")),
            })
            job.push_event({"type": "progress", "url": url, **job.to_dict()})
            return result

        async with httpx.AsyncClient(
            headers=BROWSER_HEADERS,
            follow_redirects=True,
            timeout=httpx.Timeout(HTTP_TIMEOUT),
        ) as http_client:
            run_results = await asyncio.gather(
                *(tracked_process(u, n) for u, n in valid_pairs)
            )

        if sheets_writer is not None:
            sheets_writer.flush()
        cache.save()

        res_iter = iter(run_results)
        fields = [
            "company_name", "address", "city", "state", "country", "pincode",
            "multiple_locations", "source", "source_url", "evidence",
            "confidence", "status", "error", "needs_review", "processed_at",
        ]
        rows = []
        for u in urls:
            r = next(res_iter) if u else {"status": "not_found", "needs_review": True}
            rows.append({f: r.get(f) for f in fields})

        out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

        result_path = RESULTS_DIR / f"{job.job_id}_results.xlsx"
        csv_path = RESULTS_DIR / f"{job.job_id}_results.csv"
        out.to_excel(result_path, index=False)
        out.to_csv(csv_path, index=False)
        job.result_path = result_path
        job.csv_path = csv_path
        job.status = "done"
        job.finished_at = datetime.utcnow().isoformat()
        job.push_event({"type": "done", **job.to_dict()})

    except Exception as e:
        job.status = "error"
        job.error_message = str(e)[:300]
        job.finished_at = datetime.utcnow().isoformat()
        job.push_event({"type": "error", **job.to_dict()})


@app.post("/api/jobs/{job_id}/start")
async def start_job(job_id: str, background_tasks: BackgroundTasks, _: bool = Depends(require_auth)):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status not in ("queued",):
        raise HTTPException(status_code=409, detail=f"Job is already {job.status}")
    background_tasks.add_task(run_extraction, job)
    return {"job_id": job_id, "status": "running"}


# ---------------------------------------------------------------------------
# SSE progress stream
# ---------------------------------------------------------------------------

@app.get("/api/jobs/{job_id}/stream")
async def stream_progress(job_id: str, request: Request, _: bool = Depends(require_auth)):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_generator() -> AsyncGenerator[str, None]:
        # Send current state immediately
        yield f"data: {json.dumps({'type': 'status', **job.to_dict()})}\n\n"

        if job.status in ("done", "error"):
            return

        q = job.subscribe()
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(q.get(), timeout=25.0)
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("type") in ("done", "error"):
                        break
                except asyncio.TimeoutError:
                    # Heartbeat so the connection stays alive
                    yield ": heartbeat\n\n"
        finally:
            job.unsubscribe(q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Status + download
# ---------------------------------------------------------------------------

@app.get("/api/jobs/{job_id}/status")
async def get_status(job_id: str, _: bool = Depends(require_auth)):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


@app.get("/api/jobs/{job_id}/results")
async def get_results(job_id: str, _: bool = Depends(require_auth)):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job_id": job_id, "results": job.results}


@app.post("/api/jobs/{job_id}/results/{row_index}/review")
async def review_result(job_id: str, row_index: int, request: Request, _: bool = Depends(require_auth)):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if row_index < 0 or row_index >= len(job.results):
        raise HTTPException(status_code=404, detail="Row not found")
    body = await request.json()
    row = job.results[row_index]
    if "address" in body:
        row["address"] = str(body["address"]).strip()
    if "city" in body:
        row["city"] = str(body["city"]).strip()
    if "pincode" in body:
        row["pincode"] = str(body["pincode"]).strip()
    if row["status"] == "needs_review":
        job.needs_review = max(0, job.needs_review - 1)
        job.found += 1
    row["status"] = "found"
    row["needs_review"] = False
    return {"ok": True, "row": row, "job": job.to_dict()}


@app.post("/api/jobs/{job_id}/retry-waiting")
async def retry_waiting_rows(job_id: str, background_tasks: BackgroundTasks, _: bool = Depends(require_auth)):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    waiting = [r for r in job.results if r.get("status") == "pending"]
    if not waiting:
        return {"ok": True, "retried": 0, "status": job.status}
    job.status = "running"

    async def _retry_bg():
        import httpx
        from ai_extractor import QuotaExhaustedError, extract_with_gemini
        from config import BROWSER_HEADERS, CONCURRENCY, HTTP_TIMEOUT, USE_PLACES
        from extractors import extract_indian_address_regex, extract_jsonld, extract_relevant_snippet
        from fetcher import fetch_pages_httpx, fetch_pages_playwright, normalize_url
        from places import lookup_google_places

        sem = asyncio.Semaphore(CONCURRENCY)
        async with httpx.AsyncClient(
            headers=BROWSER_HEADERS, follow_redirects=True, timeout=httpx.Timeout(HTTP_TIMEOUT)
        ) as http_client:
            async def _one(row: dict[str, Any]):
                url = normalize_url(row["website"])
                if not url:
                    return
                async with sem:
                    try:
                        pages = await fetch_pages_httpx(url, http_client)
                        used_pw = False
                        if not pages:
                            pages = await fetch_pages_playwright(url)
                            used_pw = bool(pages)
                        extracted = None
                        if pages:
                            extracted = extract_jsonld(pages) or extract_indian_address_regex(pages)
                            if extracted and used_pw:
                                extracted["source"] = "playwright"
                            if not extracted:
                                snippet, primary_url = extract_relevant_snippet(pages)
                                extracted = await extract_with_gemini(snippet, primary_url)
                        if not extracted and USE_PLACES:
                            extracted = await lookup_google_places(http_client, row["company_name"], url)

                        job.pending = max(0, job.pending - 1)
                        if extracted:
                            row.update(extracted)
                            is_rev = row.get("confidence") == "low" or bool(row.get("multiple_locations"))
                            row["status"] = "needs_review" if is_rev else "found"
                            row["needs_review"] = is_rev
                            row["error"] = ""
                            if is_rev:
                                job.needs_review += 1
                            else:
                                job.found += 1
                        else:
                            row["status"] = "not_found"
                            row["needs_review"] = True
                            job.not_found += 1
                    except QuotaExhaustedError:
                        pass
                    except Exception as exc:
                        job.pending = max(0, job.pending - 1)
                        row["status"] = "error"
                        row["error"] = str(exc)[:200]
                        job.error += 1

            await asyncio.gather(*(_one(r) for r in waiting))
        job.status = "done"

    background_tasks.add_task(_retry_bg)
    return {"ok": True, "retried": len(waiting), "status": "running"}


@app.get("/api/jobs/{job_id}/download")
async def download_results(job_id: str, format: str = "xlsx", _: bool = Depends(require_auth)):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != "done":
        raise HTTPException(status_code=409, detail="Results not ready yet")

    fmt = format.lower()
    if fmt == "csv":
        if not job.csv_path or not job.csv_path.exists():
            raise HTTPException(status_code=404, detail="CSV file not found")
        return FileResponse(
            path=str(job.csv_path),
            filename=f"locations_{job.job_id}.csv",
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="locations_{job.job_id}.csv"'},
        )

    if not job.result_path or not job.result_path.exists():
        raise HTTPException(status_code=404, detail="Excel file not found")
    return FileResponse(
        path=str(job.result_path),
        filename=f"locations_{job.job_id}.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="locations_{job.job_id}.xlsx"'},
    )


# ---------------------------------------------------------------------------
# Serve static frontend
# ---------------------------------------------------------------------------

app.mount("/", StaticFiles(directory=str(Path(__file__).parent / "static"), html=True), name="static")
