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

# Complete 2-digit India Post postal-circle / prefix -> State mapping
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
    "79": "North Eastern",
    "80": "Bihar", "81": "Bihar", "82": "Bihar", "83": "Jharkhand", "84": "Bihar", "85": "Bihar",
}

# 3-digit postal-circle overrides within shared 2-digit prefixes
PINCODE_PREFIX3_TO_STATE = {
    "244": "Uttar Pradesh",
    "246": "Uttarakhand", "247": "Uttar Pradesh", "248": "Uttarakhand", "249": "Uttarakhand",
    "262": "Uttarakhand", "263": "Uttarakhand",
    "403": "Goa",
    "605": "Puducherry",
    "682": "Kerala",
    "737": "Sikkim",
    "790": "Arunachal Pradesh", "791": "Arunachal Pradesh", "792": "Arunachal Pradesh",
    "793": "Meghalaya", "794": "Meghalaya",
    "795": "Manipur",
    "796": "Mizoram",
    "797": "Nagaland", "798": "Nagaland",
    "799": "Tripura",
}

CITY_ALIASES = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "gurgaon": "Gurugram",
    "calcutta": "Kolkata",
    "cochin": "Kochi",
}

CITY_TO_STATE = {
    "mumbai": "Maharashtra", "navi mumbai": "Maharashtra", "thane": "Maharashtra", "pune": "Maharashtra", "nagpur": "Maharashtra",
    "delhi": "Delhi", "new delhi": "Delhi",
    "bengaluru": "Karnataka", "bangalore": "Karnataka",
    "hyderabad": "Telangana",
    "chennai": "Tamil Nadu", "madras": "Tamil Nadu", "coimbatore": "Tamil Nadu", "madurai": "Tamil Nadu", "erode": "Tamil Nadu", "tirupur": "Tamil Nadu",
    "kolkata": "West Bengal", "calcutta": "West Bengal",
    "ahmedabad": "Gujarat", "surat": "Gujarat", "vadodara": "Gujarat", "rajkot": "Gujarat",
    "gurugram": "Haryana", "gurgaon": "Haryana", "faridabad": "Haryana",
    "noida": "Uttar Pradesh", "greater noida": "Uttar Pradesh", "ghaziabad": "Uttar Pradesh", "lucknow": "Uttar Pradesh", "kanpur": "Uttar Pradesh",
    "jaipur": "Rajasthan",
    "kochi": "Kerala", "cochin": "Kerala", "thiruvananthapuram": "Kerala",
    "indore": "Madhya Pradesh", "bhopal": "Madhya Pradesh",
    "chandigarh": "Chandigarh",
    "ludhiana": "Punjab", "amritsar": "Punjab", "mohali": "Punjab",
    "patna": "Bihar", "ranchi": "Jharkhand", "bhubaneswar": "Odisha",
    "visakhapatnam": "Andhra Pradesh", "vijayawada": "Andhra Pradesh",
    "bombay": "Maharashtra",
}

JUNK_TOKENS = (
    "working hours", "important links", "catalogue", "for distributor queries",
    "email:", "cin:", "web :", "phone:", "tel:", "customer care:",
)

_LEADING_STRIP_RE = re.compile(
    r"^(?:(?:mr|ms|mrs|dr)\.?\s+[A-Za-z.\s]{2,40},?\s*)?"
    r"(?:contact\s+us|contact|catalogue|home|about\s+us|about|menu|careers|login|cart|"
    r"registered\s+office|regd\.?\s*office|corporate\s+office|head\s+office|headquarters|communication\s+address|address)\s*[:\-–,]?\s*",
    re.IGNORECASE,
)

_LEADING_QUESTION_RE = re.compile(r"^[^?]{3,160}\?\s*[,:\-–]?\s*")
_LEGAL_NAME_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9.&'\-\s]{2,55}?\b(?:Pvt\.?\s*Ltd\.?|Private\s+Limited|Limited|Ltd\.?|LLP|Inc\.?|Corp\.?))\b"
)
_LEADING_LEGAL_SEG_RE = re.compile(
    r"^([^,]{2,80}\b(?:Pvt\.?|Private|Ltd\.?|Limited|LLP|Inc\.?|Corp\.?)\b[^,]*),\s*",
    re.IGNORECASE,
)
_STREET_START_RE = re.compile(
    r"^(?:"
    r"#\s*\d+[A-Za-z0-9/\-]*"
    r"|no\.?\s*[:\-]?\s*\d+"
    r"|plot\b"
    r"|\d+[A-Za-z0-9/\-]*"
    r"|[A-Za-z]\s*-\s*\d+"
    r"|(?:floor|tower|unit|suite|block|door|survey|flat|phase|sector|wing|ground|level|building|bldg)\b"
    r"|[A-Za-z][A-Za-z0-9.&'\-\s]{1,50}\b(?:park|plaza|tower|towers|estate|crest|emporium|cyberscape|house|bhavan|complex|center|centre|mall|chambers|arcade)\b"
    r"|[A-Za-z][A-Za-z0-9.&'\-\s]{1,50}(?:,\s*(?:#?\d|[A-Za-z]-\d|unit|plot|floor|tower|no\.?|building|road|marg|street|opp))"
    r")",
    re.IGNORECASE,
)


def extract_legal_name(text: str = "") -> str:
    m = _LEGAL_NAME_RE.search(text or "")
    return _clean_text(m.group(1)) if m else ""


def split_leading_legal_name(raw: str = "") -> tuple[str, str]:
    """
    If address starts with a segment containing Pvt/Private/Ltd/Limited/LLP/Inc/Corp
    (up to the first comma), remove it from the address and return (cleaned_rest, legal_name).
    """
    txt = _clean_text(raw).strip(" \t\r\n,;:-–—'\"‘’“”")
    for _ in range(2):
        txt = _LEADING_QUESTION_RE.sub("", txt).strip(" \t\r\n,;:-–—'\"‘’“”")
    for _ in range(5):
        nt = _LEADING_STRIP_RE.sub("", txt).strip(" \t\r\n,;:-–—'\"‘’“”")
        if nt == txt:
            break
        txt = nt
    m = _LEADING_LEGAL_SEG_RE.match(txt)
    if m:
        legal = _clean_text(m.group(1)).strip(" ,;:-")
        rest = txt[m.end():].strip(" ,;:-")
        return rest, legal
    return txt, ""


def looks_like_street_address(addr: str = "") -> bool:
    """Return True if addr starts with a street/building-like part."""
    s = (addr or "").strip()
    if not s or has_junk_text(s):
        return False
    return bool(_STREET_START_RE.match(s))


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


def normalize_city(city: str = "") -> str:
    """Normalize common Indian city aliases (e.g. Bangalore -> Bengaluru, Gurgaon -> Gurugram)."""
    c = _clean_text(city)
    if not c:
        return ""
    return CITY_ALIASES.get(c.lower(), c)


def is_city_name(value: str = "") -> bool:
    """Return True if value is a known Indian city name (excluding city-states Delhi/Chandigarh when used as state)."""
    v = _clean_text(value).lower()
    if not v or v in ("delhi", "new delhi", "chandigarh", "puducherry"):
        return False
    if v in CITY_ALIASES or v in CITY_TO_STATE:
        return True
    return any(c.lower() == v for c in INDIAN_CITIES)


def derive_city_from_pincode(pincode: str = "") -> str:
    pin = re.sub(r"\D", "", str(pincode or ""))
    if len(pin) == 6 and pin[:3] in PINCODE_PREFIX3_TO_CITY:
        return normalize_city(PINCODE_PREFIX3_TO_CITY[pin[:3]])
    return ""


def derive_state(pincode: str = "", city: str = "") -> str:
    """Derive Indian state from 3/2-digit India Post pincode prefix first, then city name."""
    pin = re.sub(r"\D", "", str(pincode or ""))
    if len(pin) == 6:
        if pin[:3] in PINCODE_PREFIX3_TO_STATE:
            return PINCODE_PREFIX3_TO_STATE[pin[:3]]
        if pin[:2] in PINCODE_PREFIX_TO_STATE:
            return PINCODE_PREFIX_TO_STATE[pin[:2]]
    if city:
        return CITY_TO_STATE.get(normalize_city(city).lower(), CITY_TO_STATE.get(city.strip().lower(), ""))
    return ""


def clean_address_text(raw: str) -> str:
    """
    Strip headings ending with '?', leading nav words ('Catalogue', 'Contact',
    'Home', 'About', 'Menu', 'Careers', 'Login', 'Cart'), labels ('Address:',
    'Registered Office:', etc.), leading legal company segments, quotes,
    repeated commas, and trailing junk after the 6-digit pincode.
    """
    txt, _ = split_leading_legal_name(raw)

    # Remove any remaining leading nav/label words after stripping legal segment
    for _ in range(4):
        new_txt = _LEADING_STRIP_RE.sub("", txt).strip(" \t\r\n,;:-–—'\"‘’“”")
        if new_txt == txt:
            break
        txt = new_txt

    # Cut off at trailing junk tokens
    for tok in JUNK_TOKENS:
        idx = txt.lower().find(tok)
        if idx > 10:
            txt = txt[:idx].strip(" \t\r\n,;:-–—'\"‘’“”")

    # Truncate right after the first 6-digit pincode if present
    m = PINCODE_RE.search(txt)
    if m:
        txt = txt[: m.end()].strip(" \t\r\n,;:-–—'\"‘’“”")

    # Collapse double/repeated commas (e.g. 'Area,, New Delhi' -> 'Area, New Delhi')
    txt = re.sub(r"\s*,\s*(?:,\s*)+", ", ", txt)
    # Normalize spacing after commas (e.g. 'Road,4th' -> 'Road, 4th')
    txt = re.sub(r",(?=\S)", ", ", txt)
    return txt.strip(" \t\r\n,;:-–—'\"‘’“”")


def strip_trailing_geo(
    street: str,
    city: str = "",
    state: str = "",
    pincode: str = "",
) -> str:
    """
    Remove repeated trailing city, state, 'India', and pincode from the street part
    so `address` holds street-only and `full_address` adds `, city, state pincode`.
    """
    s = _clean_text(street).strip(" \t\r\n,;:-–—'\"‘’“”")
    if not s:
        return ""

    # Build tokens to strip from the tail repeatedly
    geo_tokens: list[str] = ["india"]
    if pincode:
        geo_tokens.append(re.escape(str(pincode).strip()))
    if state:
        geo_tokens.append(re.escape(state.strip()))
    if city:
        c_norm = normalize_city(city).strip()
        geo_tokens.append(re.escape(c_norm))
        # Also include aliases pointing to this city (e.g. Bangalore for Bengaluru)
        for alias, target in CITY_ALIASES.items():
            if target.lower() == c_norm.lower():
                geo_tokens.append(re.escape(alias))
        if c_norm.lower() == "new delhi":
            geo_tokens.append("delhi")

    # Strip combinations like "Kolkata - INDIA", "India – 560041", ", Karnataka, 560029", etc.
    token_alt = "|".join(sorted(set(geo_tokens), key=len, reverse=True))
    tail_re = re.compile(
        rf"(?:[\s,\-–—/]+(?:{token_alt}))+\s*$",
        re.IGNORECASE,
    )
    for _ in range(6):
        ns = tail_re.sub("", s).strip(" \t\r\n,;:-–—")
        if ns == s or len(ns) < 6:
            break
        s = ns
    return re.sub(r"\s*,\s*(?:,\s*)+", ", ", s).strip(" \t\r\n,;:-–—")


def format_full_address(
    street: str,
    city: str = "",
    state: str = "",
    pincode: str = "",
) -> str:
    """Build full_address as 'street, city, state pincode'."""
    parts = [p for p in (street.strip(), city.strip()) if p]
    tail = " ".join(p for p in (state.strip(), str(pincode or "").strip()) if p)
    if tail:
        parts.append(tail)
    return ", ".join(parts)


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
    street = clean_address_text(best["address"])
    locality = normalize_city(best["city"])
    region = _clean_text(best["state"])
    raw_pin = re.sub(r"\D", "", str(best["pincode"] or ""))

    # Build full address & evidence from structured PostalAddress fields
    structured_parts = [p for p in (street, locality, region, raw_pin, best["country"]) if p]
    full_structured = ", ".join(structured_parts)

    # Accept 6-digit pincode appearing in streetAddress or postalCode
    pin_m = PINCODE_RE.search(raw_pin) or PINCODE_RE.search(full_structured)
    pin = pin_m.group(1) if pin_m else ""

    # Derive city from pincode, then locality, then region (if region is a city), then address text
    region_as_city = normalize_city(region) if is_city_name(region) else ""
    city = derive_city_from_pincode(pin) or locality or region_as_city or _match_city(full_structured)
    city = normalize_city(city)

    # Derive state from pincode/city first; never use addressRegion as state if it is a city name
    state = derive_state(pin, city)
    if not state and region and not is_city_name(region):
        state = region

    full_address = clean_address_text(", ".join(p for p in (street, locality, state or region, pin) if p))
    evidence = full_structured[:300]
    is_store_only = any(tok in full_structured.lower() for tok in LOWER_PRIORITY_TOKENS)
    confidence = "medium" if is_store_only else ("high" if (full_address and (city or pin)) else "medium")
    multiple = len({(c["address"], c["pincode"]) for _, c in all_candidates}) > 1

    return {
        **best,
        "address": full_address or street,
        "city": city,
        "state": state,
        "pincode": str(pin) if pin else "",
        "multiple_locations": multiple,
        "store_only": is_store_only,
        "source": "jsonld",
        "source_url": best_url,
        "evidence": evidence,
        "confidence": confidence,
    }


# ---------------------------------------------------------------------------
# 2. Regex / Footer & Contact Extractor (Indian addresses)
# ---------------------------------------------------------------------------

def _match_city(text: str) -> str:
    lower = text.lower()
    for city in INDIAN_CITIES:
        if re.search(rf"\b{re.escape(city.lower())}\b", lower):
            return normalize_city(city)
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

_ADDR_BLOCK_RE = re.compile(
    r"registered office|regd\.? office|corporate office|head office|head ?quarters?|"
    r"office address|our address|reach us at|visit us|\bmanufactured (by|at)\b|marketed by",
    re.IGNORECASE,
)


def _address_blocks(soup: BeautifulSoup, limit: int = 6) -> list[str]:
    """Short text blocks anywhere on the page that look like an address (not only in <footer>)."""
    blocks: list[str] = []
    seen: set[str] = set()
    candidates = list(soup.find_all("address"))
    for node in soup.find_all(string=_ADDR_BLOCK_RE):
        parent = node.parent
        # Climb a little so the block includes the address lines that follow the label.
        for _ in range(2):
            if parent is not None and len(parent.get_text(" ", strip=True)) < 120 and parent.parent is not None:
                parent = parent.parent
        if parent is not None:
            candidates.append(parent)
    for el in candidates:
        txt = _clean_text(el.get_text(" ", strip=True))
        if 15 <= len(txt) <= 500 and txt not in seen:
            seen.add(txt)
            blocks.append(txt)
        if len(blocks) >= limit:
            break
    return blocks


def extract_relevant_snippet(
    pages: list[tuple[str, str]], max_chars: int = 3500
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

        if any(k in page_url.lower() for k in ("contact", "about", "privacy", "terms", "legal", "policies", "locat", "store")):
            txt = _clean_text(soup.get_text(" ", strip=True))
            if txt:
                sections.append(txt[:1000])

        for blk in _address_blocks(soup):
            if not any(blk in sec for sec in sections):
                sections.append(blk)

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
