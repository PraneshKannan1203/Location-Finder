"""
Last-Resort AI Extractor (Step 4: Gemini Flash on small snippet only)
--------------------------------------------------------------------
- Sends ONLY the small relevant footer/contact snippet (never the whole page).
- Prompts Gemini for strict JSON: address, city, state, country, pincode, evidence.
- Rule: if no address appears in the text, return NOT_FOUND. Never guess.
- Verifies in code that the 'evidence' quote actually appears in the snippet;
  rejects the result if it does not.
- On 429 / RESOURCE_EXHAUSTED: exponential backoff with jitter, then raises
  QuotaExhaustedError so the pipeline marks the row 'pending' for re-run.
"""

import asyncio
import json
import random
import re
from typing import Any, Optional

from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel, Field

from config import GEMINI_API_KEY, GEMINI_MODEL


class QuotaExhaustedError(Exception):
    """Raised when Gemini returns 429 / RESOURCE_EXHAUSTED after backoff."""


class AIAddressResult(BaseModel):
    address: Optional[str] = Field(None)
    city: Optional[str] = Field(None)
    state: Optional[str] = Field(None)
    country: Optional[str] = Field(None)
    pincode: Optional[str] = Field(None)
    evidence: str = Field("NOT_FOUND")


AI_SYSTEM_PROMPT = """\
You extract the head-office / registered-office address from a small website text snippet.
Rules:
1. Use ONLY the provided text snippet. Never guess, infer, or use outside knowledge.
2. Return strict JSON with keys: address, city, state, country, pincode, evidence.
3. "evidence" MUST be an exact, verbatim quote copied from the snippet containing the address.
4. If no physical address appears in the text, set address/city/state/country/pincode to null and evidence to "NOT_FOUND".
"""


_ADDRESS_WORDS_RE = re.compile(
    r"registered office|regd\.? office|corporate office|head office|headoffice|head quarter|headquarter|"
    r"\baddress\b|\bfloor\b|\broad\b|\brd\.|\bstreet\b|\bnagar\b|\bplot no|\bbuilding\b|\btower\b|"
    r"\bsector\b|\bindustrial (area|estate)\b|\bpark\b.*\b(india|pin)\b|\bcin\s*[:\-]?\s*[lu]\d{5}",
    re.IGNORECASE,
)


def looks_like_address_text(snippet: str) -> bool:
    """
    True if the snippet could plausibly contain a postal address. This replaces the old
    "must contain a 6-digit pincode" gate, which skipped every site whose address is
    written without a pincode (or outside India) before Gemini ever saw it.
    """
    if re.search(r"\b[1-9]\d{5}\b", snippet):
        return True
    if _ADDRESS_WORDS_RE.search(snippet):
        return True
    try:
        from extractors import INDIAN_STATES
        low = snippet.lower()
        return any(st.lower() in low for st in INDIAN_STATES)
    except Exception:
        return False


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def verify_evidence_in_snippet(evidence: str, snippet: str) -> bool:
    """Verify that the AI's evidence quote actually appears in the snippet."""
    ev = _norm_ws(evidence)
    if not ev or ev == "not_found" or len(ev) < 8:
        return False
    snip = _norm_ws(snippet)
    if ev in snip:
        return True
    # Allow minor punctuation differences by checking longest 25-char substring
    if len(ev) > 25 and ev[:25] in snip:
        return True
    return False


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "QUOTA" in msg


async def extract_with_gemini_with_reason(
    snippet: str,
    source_url: str,
    max_retries: int = 2,
) -> tuple[Optional[dict[str, Any]], str]:
    """
    Call Gemini Flash on the small snippet.
    Returns (extracted_dict_or_None, reason).
    Logs snippet length and outcome (NOT_FOUND, rejected evidence, or error type+msg).
    Raises QuotaExhaustedError on 429/quota errors after backoff.
    """
    snip_len = len(snippet or "")
    if not GEMINI_API_KEY:
        reason = "ai_skipped: GEMINI_API_KEY not set"
        print(f"    [Stage 3 AI] {source_url} -> snippet_len={snip_len}, {reason}")
        return None, reason
    if not snippet.strip():
        reason = "ai_skipped: empty snippet"
        print(f"    [Stage 3 AI] {source_url} -> snippet_len=0, {reason}")
        return None, reason
    if not looks_like_address_text(snippet):
        reason = "ai_skipped_no_address_signal"
        print(f"    [Stage 3 AI] {source_url} -> snippet_len={snip_len}, {reason}")
        return None, reason

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=genai_types.HttpOptions(api_version="v1beta"),
    )
    config = genai_types.GenerateContentConfig(
        system_instruction=AI_SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=AIAddressResult,
        temperature=0.0,
    )

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            resp = await client.aio.models.generate_content(
                model=GEMINI_MODEL,
                contents=f"<snippet>\n{snippet}\n</snippet>",
                config=config,
            )
            raw = resp.text or ""
            parsed = AIAddressResult.model_validate_json(raw)

            if parsed.evidence.strip().upper() == "NOT_FOUND" or not parsed.address:
                reason = f"ai_NOT_FOUND (snippet_len={snip_len})"
                print(f"    [Stage 3 AI] {source_url} -> {reason}")
                return None, reason

            if not verify_evidence_in_snippet(parsed.evidence, snippet):
                reason = f"ai_evidence_rejected (snippet_len={snip_len})"
                print(f"    [Stage 3 AI] {source_url} -> {reason}")
                return None, reason

            confidence = "medium" if (parsed.city or parsed.pincode) else "low"
            print(f"    [Stage 3 AI] {source_url} -> succeeded (snippet_len={snip_len}, conf={confidence})")
            return {
                "company_name": "",
                "address": parsed.address,
                "city": parsed.city or "",
                "state": parsed.state or "",
                "country": parsed.country or "",
                "pincode": parsed.pincode or "",
                "multiple_locations": False,
                "source": "ai",
                "source_url": source_url,
                "evidence": parsed.evidence[:300],
                "confidence": confidence,
            }, "ai_ok"
        except Exception as exc:
            last_exc = exc
            if _is_quota_error(exc):
                if attempt < max_retries:
                    delay = (2.0 ** attempt) * 2.0 + random.uniform(0.2, 1.5)
                    await asyncio.sleep(delay)
                    continue
                raise QuotaExhaustedError(str(exc)[:200]) from exc
            reason = f"ai_error: {type(exc).__name__}: {str(exc)[:140]}"
            print(f"    [Stage 3 AI] {source_url} -> snippet_len={snip_len}, {reason}")
            return None, reason

    if last_exc and _is_quota_error(last_exc):
        raise QuotaExhaustedError(str(last_exc)[:200])
    return None, "ai_unknown_error"


async def extract_with_gemini(
    snippet: str,
    source_url: str,
    max_retries: int = 2,
) -> Optional[dict[str, Any]]:
    res, _ = await extract_with_gemini_with_reason(snippet, source_url, max_retries=max_retries)
    return res
