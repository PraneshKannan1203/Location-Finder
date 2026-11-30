"""
Google Places API Fallback (Step 5: optional via USE_PLACES=true/false)
------------------------------------------------------------------------
Queries Google Places FindPlaceFromText + Place Details using
"company name + domain".
"""

from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from config import GOOGLE_PLACES_API_KEY, USE_PLACES

PLACES_FIND_URL = "https://maps.googleapis.com/maps/api/place/findplacefromtext/json"
PLACES_DETAILS_URL = "https://maps.googleapis.com/maps/api/place/details/json"


async def lookup_google_places(
    http_client: httpx.AsyncClient,
    company_name: str,
    website: str,
) -> Optional[dict[str, Any]]:
    """
    Optional Google Places lookup. Returns None if USE_PLACES is false
    or GOOGLE_PLACES_API_KEY is not set.
    """
    if not USE_PLACES or not GOOGLE_PLACES_API_KEY:
        return None

    domain = urlparse(website).netloc.lower().removeprefix("www.")
    query = f"{company_name} {domain} head office".strip()

    try:
        r1 = await http_client.get(
            PLACES_FIND_URL,
            params={
                "input": query,
                "inputtype": "textquery",
                "fields": "place_id,name",
                "key": GOOGLE_PLACES_API_KEY,
            },
            timeout=10.0,
        )
        if r1.status_code != 200:
            return None
        candidates = r1.json().get("candidates", [])
        if not candidates:
            return None

        place_id = candidates[0]["place_id"]
        r2 = await http_client.get(
            PLACES_DETAILS_URL,
            params={
                "place_id": place_id,
                "fields": "name,formatted_address,address_components",
                "key": GOOGLE_PLACES_API_KEY,
            },
            timeout=10.0,
        )
        if r2.status_code != 200:
            return None

        res = r2.json().get("result", {})
        formatted = res.get("formatted_address", "")
        comps = res.get("address_components", [])

        def _get(types: list[str]) -> str:
            for c in comps:
                if any(t in c.get("types", []) for t in types):
                    return c.get("long_name", "")
            return ""

        city = _get(["locality", "postal_town"]) or _get(["administrative_area_level_2"])
        state = _get(["administrative_area_level_1"])
        country = _get(["country"])
        pincode = _get(["postal_code"])

        if not formatted:
            return None

        return {
            "company_name": res.get("name") or company_name,
            "address": formatted,
            "city": city,
            "state": state,
            "country": country,
            "pincode": pincode,
            "multiple_locations": False,
            "source": "places",
            "source_url": f"https://maps.google.com/?q=place_id:{place_id}",
            "evidence": formatted[:300],
            "confidence": "medium",
        }
    except Exception:
        return None
