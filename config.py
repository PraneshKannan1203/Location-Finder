"""
Configuration for Company Location Finder.
Loads environment variables from .env in the project root.
Never hardcode or print API keys.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_DIR / ".env")

# Use a mounted data directory in production when provided. Vercel keeps its
# existing /tmp fallback; local runs continue to store files in the project.
_DEFAULT_DATA_DIR = Path("/tmp/clf_data") if os.getenv("VERCEL") else PROJECT_DIR
DATA_DIR = Path(os.getenv("DATA_DIR") or _DEFAULT_DATA_DIR).expanduser().resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Gemini AI
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

# Google Places API fallback (optional)
GOOGLE_PLACES_API_KEY = os.getenv("GOOGLE_PLACES_API_KEY", "").strip()
USE_PLACES = os.getenv("USE_PLACES", "false").strip().lower() in ("1", "true", "yes")

# Gemini Google Search grounding fallback (last resort)
USE_WEB_SEARCH = os.getenv("USE_WEB_SEARCH", "false").strip().lower() in ("1", "true", "yes")
MAX_WEB_SEARCH_ROWS = int(os.getenv("MAX_WEB_SEARCH_ROWS", "300"))
WEB_SEARCH_CONCURRENCY = int(os.getenv("WEB_SEARCH_CONCURRENCY", "1"))
WEB_SEARCH_DELAY_SECONDS = float(os.getenv("WEB_SEARCH_DELAY_SECONDS", "5.0"))

# Google Sheets (for later step)
GOOGLE_CREDENTIALS_PATH = os.getenv("GOOGLE_CREDENTIALS_PATH", "").strip()
GOOGLE_SHEET_ID = os.getenv("GOOGLE_SHEET_ID", "").strip()

# Pipeline reliability settings
SKIP_WEBSITE_CHECK = os.getenv("SKIP_WEBSITE_CHECK", "false").strip().lower() in ("1", "true", "yes")
STAGE0_CONCURRENCY = int(os.getenv("STAGE0_CONCURRENCY", "50"))
CONCURRENCY = int(os.getenv("CONCURRENCY", "4"))          # 3-5 rows concurrently
HTTP_TIMEOUT = float(os.getenv("HTTP_TIMEOUT", "12.0"))
PLAYWRIGHT_TIMEOUT_MS = int(os.getenv("PLAYWRIGHT_TIMEOUT_MS", "20000"))

# Business-type classification (B2B / B2C / Services)
CLASSIFY_BUSINESS = os.getenv("CLASSIFY_BUSINESS", "true").strip().lower() in ("1", "true", "yes")
# auto   = ask Gemini unless the keyword heuristic is already decisive
# always = ask Gemini for every site (most accurate, uses more quota)
# never  = keyword heuristic only (no API calls)
CLASSIFY_AI_MODE = os.getenv("CLASSIFY_AI_MODE", "auto").strip().lower()
CLASSIFY_CONCURRENCY = int(os.getenv("CLASSIFY_CONCURRENCY", "4"))

# Cache lifetimes (days). Dead-site results are short-lived so a site that
# comes back online (or a one-off timeout) is re-checked on the next run.
CACHE_TTL_DAYS_FOUND = int(os.getenv("CACHE_TTL_DAYS_FOUND", "30"))
CACHE_TTL_DAYS_DEAD = int(os.getenv("CACHE_TTL_DAYS_DEAD", "2"))

# SQLite database path
DB_PATH = DATA_DIR / "locations.db"

# Paths to try on each website (in order)
TARGET_PATHS = [
    "/",
    "/contact",
    "/contact-us",
    "/pages/contact-us",
    "/about",
    "/about-us",
    "/investors",
    "/store-locator",
    "/privacy-policy",
    "/terms",
]

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-IN,en-US;q=0.9,en;q=0.8",
}
