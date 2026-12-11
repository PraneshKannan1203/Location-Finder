"""
Last-Resort Web Search Step (Gemini + Google Search Grounding)
--------------------------------------------------------------
Runs ONLY for rows still 'not_found' after Pass 1-3.
- Uses Gemini Flash with google_search grounding tool, temperature=0.
- Validates: 6-digit pincode matching city/state, source_url & evidence present,
  company name/domain in evidence, and source trust.
- Returns (result_dict_or_None, validation_reason).
"""

import asyncio
import json
import random
import re
from typing import Any, Optional

from google import genai
from google.genai import types as genai_types

from ai_extractor import QuotaExhaustedError, _is_quota_error
from config import GEMINI_API_KEY, GEMINI_MODEL
from extractors import clean_address_text, derive_state, is_city_name, normalize_city

DIRECTORY_DOMAINS = (
    "indiamart.com",
    "justdial.com",
    "sulekha.com",
    "tradeindia.com",
    "yellowpages",
    "ambitionbox.com",
    "glassdoor.",
)

WEB_SEARCH_PROMPT = """\
Find the Indian head-office or registered-office address for this company using Google Search.
Return ONLY valid JSON (no markdown, no extra text) with these exact keys:
{
  "address": "street address up to pincode",
  "city": "city name",
  "state": "state name",
  "pincode": "6-digit pincode",
  "source_url": "exact URL from search results",
  "evidence": "exact quote from search results containing company name and address",
  "multiple_locations": false
}
If no reliable address is found in the search results, return ONLY:
{"status": "NOT_FOUND"}

Rules:
- Never guess or invent an address. Use ONLY addresses found in the search results.
- Prefer "registered office", then "corporate/head office".
- Prefer the company's own website, government/MCA filings, or LinkedIn.
"""


def _extract_json_obj(raw: str) -> Optional[dict[str, Any]]:
    txt = (raw or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def validate_web_search_result(
    data: dict[str, Any],
    company_name: str,
    domain: str,
    source_links: list[str],
) -> tuple[bool, str, str]:
    """
    Validate web_search output.
    Returns (is_valid, reason, confidence).
    """
    pin = re.sub(r"\D", "", str(data.get("pincode") or ""))
    if len(pin) != 6:
        return False, "rejected: pincode not 6 digits", "low"

    city = str(data.get("city") or "").strip()
    state = str(data.get("state") or "").strip()
    derived = derive_state(pin, city)
    if state and derived and state.lower() != derived.lower():
        # Allow Delhi / New Delhi equivalence
        if not ({state.lower(), derived.lower()} <= {"delhi", "new delhi"}):
            return False, f"rejected: pincode {pin} ({derived}) mismatches state '{state}'", "low"

    source_url = str(data.get("source_url") or "").strip()
    if not source_url and source_links:
        source_url = source_links[0]
        data["source_url"] = source_url
    if not source_url:
        return False, "rejected: missing source_url", "low"

    evidence = str(data.get("evidence") or "").strip()
    if not evidence:
        return False, "rejected: empty evidence", "low"

    # Company match check: company name (or first significant word) or bare domain in evidence
    ev_lower = evidence.lower()
    dom_base = domain.lower().removeprefix("www.").split(".")[0]
    name_words = [w.lower() for w in re.split(r"[\s/&]+", company_name) if len(w) >= 3]
    matched = (dom_base and dom_base in ev_lower) or any(w in ev_lower for w in name_words)
    if not matched:
        return False, "rejected: company name/domain not in evidence", "low"

    # Source trust check
    src_lower = source_url.lower()
    is_directory = any(d in src_lower for d in DIRECTORY_DOMAINS)
    confidence = "low" if is_directory else "medium"
    return True, "valid", confidence


async def search_company_web(
    company_name: str,
    domain: str,
    max_retries: int = 2,
) -> tuple[Optional[dict[str, Any]], str]:
    """
    Run Gemini + google_search grounding for one company.
    Returns (result_dict_or_None, outcome_reason).
    Raises QuotaExhaustedError on 429 after backoff.
    """
    if not GEMINI_API_KEY:
        return None, "skipped: GEMINI_API_KEY not set"

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=genai_types.HttpOptions(api_version="v1beta"),
    )
    config = genai_types.GenerateContentConfig(
        tools=[genai_types.Tool(google_search=genai_types.GoogleSearch())],
        temperature=0.0,
    )
    prompt = f"{WEB_SEARCH_PROMPT}\n\nCompany: {company_name}\nWebsite domain: {domain}"

    for attempt in range(max_retries + 1):
        try:
            resp = await client.aio.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=config,
            )

            # Extract grounding metadata (search queries + source links)
            queries: list[str] = []
            links: list[str] = []
            if resp.candidates:
                gm = getattr(resp.candidates[0], "grounding_metadata", None)
                if gm:
                    queries = list(getattr(gm, "web_search_queries", None) or [])
                    for ch in getattr(gm, "grounding_chunks", None) or []:
                        web = getattr(ch, "web", None)
                        if web and getattr(web, "uri", None):
                            links.append(web.uri)

            obj = _extract_json_obj(resp.text or "")
            if not obj or str(obj.get("status", "")).upper() == "NOT_FOUND":
                return None, "not_found in search"

            ok, reason, conf = validate_web_search_result(obj, company_name, domain, links)
            if not ok:
                return None, reason

            pin = re.sub(r"\D", "", str(obj.get("pincode") or ""))
            city = normalize_city(str(obj.get("city") or "").strip())
            raw_state = str(obj.get("state") or "").strip()
            state = derive_state(pin, city) or (raw_state if not is_city_name(raw_state) else "")
            cleaned_addr = clean_address_text(str(obj.get("address") or ""))

            return {
                "company_name": company_name,
                "address": cleaned_addr,
                "city": city,
                "state": state,
                "country": "India",
                "pincode": pin,
                "multiple_locations": bool(obj.get("multiple_locations", False)),
                "source": "web_search",
                "source_url": str(obj.get("source_url") or ""),
                "evidence": str(obj.get("evidence") or "")[:300],
                "confidence": conf,
                "status": "needs_review",
                "needs_review": True,
                "search_queries": " | ".join(queries),
                "source_links": " | ".join(links[:5]),
            }, reason

        except Exception as exc:
            if _is_quota_error(exc):
                if attempt < max_retries:
                    delay = (2.0 ** attempt) * 2.0 + random.uniform(0.2, 1.5)
                    await asyncio.sleep(delay)
                    continue
                raise QuotaExhaustedError(str(exc)) from exc
            err_reason = f"error: {type(exc).__name__}: {str(exc)}"
            print(f"    [Stage 4 WebSearch] {domain} -> {err_reason}")
            return None, err_reason

    return None, "not_found"
