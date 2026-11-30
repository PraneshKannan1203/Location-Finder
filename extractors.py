"""
Code-only Address Extractors (Step 2: JSON-LD + Regex, no AI)
----------------------------------------------------------------
1. JSON-LD: parses <script type="application/ld+json"> for schema.org
   Organization / LocalBusiness / PostalAddress.
2. Regex: inspects <footer> and contact sections for Indian addresses
   (6-digit pincode, city, state).
3. Snippet builder: extracts ONLY the small relevant footer/contact text
   for Step 4 (Gemini AI) so we never send whole pages.
"""

import json
import re
from typing import Any, Optional

from bs4 import BeautifulSoup

# Common Indian cities & states for regex matching
INDIAN_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka",
    "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram",
    "Nagaland", "Odisha", "Orissa", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu",
    "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
    "Delhi", "New Delhi", "Chandigarh", "Puducherry", "Jammu and Kashmir",
]

INDIAN_CITIES = [
    "Mumbai", "New Delhi", "Delhi", "Bengaluru", "Bangalore", "Hyderabad",
    "Chennai", "Kolkata", "Pune", "Ahmedabad", "Gurugram", "Gurgaon", "Noida",
    "Greater Noida", "Faridabad", "Ghaziabad", "Thane", "Navi Mumbai",
    "Jaipur", "Surat", "Lucknow", "Kanpur", "Nagpur", "Indore", "Bhopal",
    "Coimbatore", "Kochi", "Cochin", "Thiruvananthapuram", "Madurai", "Erode",
    "Tirupur", "Visakhapatnam", "Vijayawada", "Patna", "Ranchi", "Bhubaneswar",
    "Chandigarh", "Mohali", "Ludhiana", "Amritsar", "Vadodara", "Rajkot",
]

HQ_KEYWORDS = (
    "registered office", "regd. office", "regd office",
    "corporate office", "head office", "headquarters", "headquarter", "hq",
)

PINCODE_RE = re.compile(r"\b([1-9]\d{5})\b")

# 2-digit Indian pincode prefix -> State
PINCODE_PREFIX_TO_STATE = {
    "11": "Delhi",
    "12": "Haryana", "13": "Haryana",
    "14": "Punjab", "15": "Punjab", "16": "Chandigarh",
    "17": "Himachal Pradesh",
    "18": "Jammu and Kashmir", "19": "Jammu and Kashmir",
    "20": "Uttar Pradesh", "21": "Uttar Pradesh", "22": "Uttar Pradesh",
    "23": "Uttar Pradesh", "24": "Uttar Pradesh", "25": "Uttar Pradesh",
    "26": "Uttar Pradesh", "27": "Uttar Pradesh", "28": "Uttar Pradesh",
    "30": "Rajasthan", "31": "Rajasthan", "32": "Rajasthan", "33": "Rajasthan", "34": "Rajasthan",
    "36": "Gujarat", "37": "Gujarat", "38": "Gujarat", "39": "Gujarat",
    "40": "Maharashtra", "41": "Maharashtra", "42": "Maharashtra", "43": "Maharashtra", "44": "Maharashtra",
    "45": "Madhya Pradesh", "46": "Madhya Pradesh", "47": "Madhya Pradesh", "48": "Madhya Pradesh",
    "49": "Chhattisgarh",
    "50": "Telangana",
    "51": "Andhra Pradesh", "52": "Andhra Pradesh", "53": "Andhra Pradesh",
    "56": "Karnataka", "57": "Karnataka", "58": "Karnataka", "59": "Karnataka",
    "60": "Tamil Nadu", "61": "Tamil Nadu", "62": "Tamil Nadu", "63": "Tamil Nadu", "64": "Tamil Nadu",
    "67": "Kerala", "68": "Kerala", "69": "Kerala",
    "70": "West Bengal", "71": "West Bengal", "72": "West Bengal", "73": "West Bengal", "74": "West Bengal",
    "75": "Odisha", "76": "Odisha", "77": "Odisha",
    "78": "Assam",
    "80": "Bihar", "81": "Bihar", "82": "Bihar", "83": "Jharkhand", "84": "Bihar", "85": "Bihar",
}

CITY_TO_STATE = {
    "mumbai": "Maharashtra", "navi mumbai": "Maharashtra", "thane": "Maharashtra", "pune": "Maharashtra", "nagpur": "Maharashtra",
    "delhi": "Delhi", "new delhi": "Delhi",
    "bengaluru": "Karnataka", "bangalore": "Karnataka",
    "hyderabad": "Telangana",
    "chennai": "Tamil Nadu", "coimbatore": "Tamil Nadu", "madurai": "Tamil Nadu", "erode": "Tamil Nadu", "tirupur": "Tamil Nadu",
    "kolkata": "West Bengal",
    "ahmedabad": "Gujarat", "surat": "Gujarat", "vadodara": "Gujarat", "rajkot": "Gujarat",
    "gurugram": "Haryana", "gurgaon": "Haryana", "faridabad": "Haryana",
    "noida": "Uttar Pradesh", "greater noida": "Uttar Pradesh", "ghaziabad": "Uttar Pradesh", "lucknow": "Uttar Pradesh", "kanpur": "Uttar Pradesh",
    "jaipur": "Rajasthan",
    "kochi": "Kerala", "cochin": "Kerala", "thiruvananthapuram": "Kerala",
    "indore": "Madhya Pradesh", "bhopal": "Madhya Pradesh",
    "chandigarh": "Chandigarh",
}

JUNK_TOKENS = (
    "working hours", "important links", "catalogue", "for distributor queries",
    "email:", "cin:", "web :", "phone:", "tel:", "customer care:",
)

_LEADING_STRIP_RE = re.compile(
    r"^(?:(?:mr|ms|mrs|dr)\.?\s+[A-Za-z.\s]{2,40},?\s*)?"
    r"(?:registered\s+office|regd\.?\s*office|corporate\s+office|head\s+office|headquarters|communication\s+address|address)\s*[:\-–]?\s*",
    re.IGNORECASE,
)


PINCODE_PREFIX3_TO_CITY = {
    "110": "New Delhi",
    "122": "Gurugram",
    "141": "Ludhiana",
    "160": "Chandigarh",
    "201": "Noida",
    "302": "Jaipur",
    "380": "Ahmedabad",
    "395": "Surat",
    "400": "Mumbai",
    "411": "Pune",
    "440": "Nagpur",
    "500": "Hyderabad",
    "560": "Bengaluru",
    "600": "Chennai",
    "638": "Erode",
    "641": "Coimbatore",
    "682": "Kochi",
    "700": "Kolkata",
    "751": "Bhubaneswar",
    "800": "Patna",
}

LOWER_PRIORITY_TOKENS = ("showroom", "store", "outlet", "branch")


def derive_city_from_pincode(pincode: str = "") -> str:
    pin = re.sub(r"\D", "", str(pincode or ""))
    if len(pin) == 6 and pin[:3] in PINCODE_PREFIX3_TO_CITY:
        return PINCODE_PREFIX3_TO_CITY[pin[:3]]
    return ""


def derive_state(pincode: str = "", city: str = "") -> str:
    """Derive Indian state from 6-digit pincode prefix or city name."""
    pin = re.sub(r"\D", "", str(pincode or ""))
    if len(pin) == 6 and pin[:2] in PINCODE_PREFIX_TO_STATE:
        return PINCODE_PREFIX_TO_STATE[pin[:2]]
    if city:
        return CITY_TO_STATE.get(city.strip().lower(), "")
    return ""


def clean_address_text(raw: str) -> str:
    """
    Strip contact names, labels ('Address:', 'Email:', 'CIN:', 'Working Hours', etc.)
    and trailing junk after the 6-digit pincode.
    """
    txt = _clean_text(raw)
    # Remove leading contact name / office label
    for _ in range(2):
        txt = _LEADING_STRIP_RE.sub("", txt).strip(" ,;:-")

    # Cut off at trailing junk tokens
    for tok in JUNK_TOKENS:
        idx = txt.lower().find(tok)
        if idx > 10:
            txt = txt[:idx].strip(" ,;:-")

    # Truncate right after the first 6-digit pincode if present
    m = PINCODE_RE.search(txt)
    if m:
        txt = txt[: m.end()].strip(" ,;:-")

    return txt


def has_junk_text(address: str) -> bool:
    lower = (address or "").lower()
    return any(tok in lower for tok in JUNK_TOKENS)


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# ---------------------------------------------------------------------------
# 1. JSON-LD Extractor
# ---------------------------------------------------------------------------

def _find_postal_addresses(obj: Any, org_name: str = "") -> list[dict[str, str]]:
    """Recursively walk JSON-LD dict/list to find PostalAddress objects."""
    found: list[dict[str, str]] = []
    if isinstance(obj, list):
        for item in obj:
            found.extend(_find_postal_addresses(item, org_name))
        return found

    if not isinstance(obj, dict):
        return found

    current_name = obj.get("name") or org_name
    if isinstance(current_name, list):
        current_name = current_name[0] if current_name else org_name

    obj_type = obj.get("@type", "")
    if isinstance(obj_type, list):
        obj_type = " ".join(str(t) for t in obj_type)

    if "PostalAddress" in str(obj_type):
        street = _clean_text(str(obj.get("streetAddress") or ""))
        city = _clean_text(str(obj.get("addressLocality") or ""))
        state = _clean_text(str(obj.get("addressRegion") or ""))
        country = _clean_text(str(obj.get("addressCountry") or ""))
        pincode = _clean_text(str(obj.get("postalCode") or ""))
        if street or (city and (state or pincode)):
            found.append({
                "company_name": _clean_text(str(current_name or "")),
                "address": street,
                "city": city,
                "state": state,
                "country": country or ("India" if PINCODE_RE.search(pincode) else ""),
                "pincode": pincode,
            })

    for v in obj.values():
        if isinstance(v, (dict, list)):
            found.extend(_find_postal_addresses(v, str(current_name or "")))
    return found


def extract_jsonld(pages: list[tuple[str, str]]) -> Optional[dict[str, Any]]:
    """Try extracting head-office address from JSON-LD across fetched pages."""
    all_candidates: list[tuple[str, dict[str, str]]] = []
    for page_url, html in pages:
        soup = BeautifulSoup(html, "html.parser")
        for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
            raw = script.string or script.get_text()
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except Exception:
                continue
            for addr in _find_postal_addresses(data):
                all_candidates.append((page_url, addr))

    if not all_candidates:
        return None

    best_url, best = all_candidates[0]
    cleaned_addr = clean_address_text(best["address"])
    # Rule: if address text contains a 6-digit pincode, use that one
    addr_pin_m = PINCODE_RE.search(cleaned_addr)
    pin = addr_pin_m.group(1) if addr_pin_m else str(best["pincode"] or "").strip()
    if pin and pin not in cleaned_addr and pin not in (best["address"] or ""):
        pin = ""

    city = derive_city_from_pincode(pin) or _match_city(cleaned_addr)
    state = derive_state(pin, city) or best["state"]
    parts = [cleaned_addr, city, state, pin, best["country"]]
    evidence = ", ".join(p for p in parts if p)
    is_store_only = any(tok in cleaned_addr.lower() for tok in LOWER_PRIORITY_TOKENS)
    confidence = "medium" if is_store_only else ("high" if (cleaned_addr and (city or pin)) else "medium")
    multiple = len({(c["address"], c["pincode"]) for _, c in all_candidates}) > 1

    return {
        **best,
        "address": cleaned_addr,
        "city": city,
        "state": state,
        "pincode": str(pin) if pin else "",
        "multiple_locations": multiple,
        "store_only": is_store_only,
        "source": "jsonld",
        "source_url": best_url,
        "evidence": evidence[:300],
        "confidence": confidence,
    }


# ---------------------------------------------------------------------------
# 2. Regex / Footer & Contact Extractor (Indian addresses)
# ---------------------------------------------------------------------------

def _match_city(text: str) -> str:
    lower = text.lower()
    for city in INDIAN_CITIES:
        if re.search(rf"\b{re.escape(city.lower())}\b", lower):
            return city
    return ""


def _match_state(text: str) -> str:
    lower = text.lower()
    for state in INDIAN_STATES:
        if re.search(rf"\b{re.escape(state.lower())}\b", lower):
            return state
    return ""


def extract_indian_address_regex(pages: list[tuple[str, str]]) -> Optional[dict[str, Any]]:
    """
    Look at <footer> and contact-like sections for Indian 6-digit pincode +
    city/state. Prioritizes lines near 'Registered Office' / 'Head Office'.
    """
    candidates: list[dict[str, Any]] = []

    for page_url, html in pages:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()

        # Prioritize footer, contact/about/investors/privacy/terms, or any page with office keywords
        blocks: list[str] = []
        for footer in soup.find_all("footer"):
            blocks.append(footer.get_text("\n", strip=True))
        full_txt = soup.get_text("\n", strip=True)
        if any(k in page_url.lower() for k in ("contact", "about", "investors", "privacy", "terms")) or any(
            kw in full_txt.lower() for kw in ("registered office", "corporate office", "head office")
        ):
            blocks.append(full_txt)
        if not blocks:
            blocks.append(full_txt)

        for block in blocks:
            lines = [_clean_text(ln) for ln in block.splitlines() if _clean_text(ln)]
            for idx, line in enumerate(lines):
                m = PINCODE_RE.search(line)
                if not m:
                    continue
                pincode = str(m.group(1))
                # Build a small window around the pincode line (2 lines before, 1 after)
                start = max(0, idx - 2)
                end = min(len(lines), idx + 2)
                raw_window = ", ".join(lines[start:end])
                if len(raw_window) < 15 or len(raw_window) > 500:
                    continue

                cleaned = clean_address_text(raw_window)
                if len(cleaned) < 12:
                    continue
                city = _match_city(cleaned)
                state = _match_state(cleaned) or derive_state(pincode, city)
                if not city and not state:
                    continue

                lower_w = raw_window.lower()
                is_regd = any(kw in lower_w for kw in ("registered office", "regd. office", "regd office"))
                is_corp = any(kw in lower_w for kw in ("corporate office", "head office", "headquarters", "hq"))
                is_store = any(tok in lower_w for tok in LOWER_PRIORITY_TOKENS) and not (is_regd or is_corp)
                city = derive_city_from_pincode(pincode) or _match_city(cleaned)
                state = derive_state(pincode, city) or _match_state(cleaned)
                candidates.append({
                    "address": cleaned,
                    "city": city,
                    "state": state,
                    "country": "India",
                    "pincode": pincode,
                    "source_url": page_url,
                    "evidence": raw_window[:300],
                    "is_regd": is_regd,
                    "is_corp": is_corp,
                    "is_store": is_store,
                })

    if not candidates:
        return None

    # Prefer Registered Office > Corporate/Head Office > non-store > store/showroom
    candidates.sort(key=lambda c: (not c["is_regd"], not c["is_corp"], c["is_store"], -len(c["address"])))
    best = candidates[0]
    distinct_pins = {c["pincode"] for c in candidates}
    multiple = len(distinct_pins) > 1
    confidence = "high" if ((best["is_regd"] or best["is_corp"]) and best["city"]) else "medium"

    return {
        "company_name": "",
        "address": best["address"],
        "city": best["city"],
        "state": best["state"],
        "country": best["country"],
        "pincode": str(best["pincode"]),
        "multiple_locations": multiple,
        "store_only": best["is_store"],
        "source": "regex",
        "source_url": best["source_url"],
        "evidence": best["evidence"],
        "confidence": confidence,
    }


# ---------------------------------------------------------------------------
# 3. Relevant Snippet Builder (for Step 4: Gemini AI)
# ---------------------------------------------------------------------------

def extract_relevant_snippet(
    pages: list[tuple[str, str]], max_chars: int = 2500
) -> tuple[str, str]:
    """
    Extract ONLY the small relevant text snippet (footer + contact/office sections)
    from fetched pages. Returns (snippet_text, primary_source_url).
    """
    parts: list[str] = []
    primary_url = pages[0][0] if pages else ""

    for page_url, html in pages:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()

        sections: list[str] = []
        for footer in soup.find_all("footer"):
            txt = _clean_text(footer.get_text(" ", strip=True))
            if txt:
                sections.append(txt[:800])

        if any(k in page_url.lower() for k in ("contact", "about", "privacy", "terms")):
            txt = _clean_text(soup.get_text(" ", strip=True))
            if txt:
                sections.append(txt[:1000])

        if sections:
            parts.append(f"=== PAGE URL: {page_url} ===\n" + "\n".join(sections))

    if not parts and pages:
        # Fallback: first 1200 chars of homepage
        soup = BeautifulSoup(pages[0][1], "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        txt = _clean_text(soup.get_text(" ", strip=True))
        parts.append(f"=== PAGE URL: {pages[0][0]} ===\n{txt[:1200]}")

    combined = "\n\n".join(parts)
    return combined[:max_chars], primary_url
