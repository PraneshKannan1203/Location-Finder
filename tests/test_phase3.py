"""
Phase 3 tests: fallback search (Nominatim / Google Places) and RPM pacer.
"""
import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from find_company_location import (
    ConcurrencyLimiter,
    RpmPacer,
    apply_location_rules,
    compute_needs_review,
    fallback_search,
    process,
    search_nominatim,
)


# ---------------------------------------------------------------------------
# 1. Nominatim fallback returns a parsed address dict
# ---------------------------------------------------------------------------

def test_nominatim_returns_address():
    async def _run():
        nominatim_response = json.dumps([
            {
                "display_name": "OpenAI, 3180 18th St, San Francisco, CA 94110, United States",
                "address": {
                    "house_number": "3180",
                    "road": "18th St",
                    "city": "San Francisco",
                    "state": "California",
                    "country": "United States",
                    "postcode": "94110",
                },
            }
        ])

        def handler(request: httpx.Request) -> httpx.Response:
            assert "nominatim.openstreetmap.org" in str(request.url)
            return httpx.Response(200, text=nominatim_response, headers={"content-type": "application/json"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await search_nominatim(client, "OpenAI", "openai.com")

        assert result is not None
        assert result["city"] == "San Francisco"
        assert result["state"] == "California"
        assert result["country"] == "United States"
        assert result["pincode"] == "94110"
        assert result["address"] == "3180 18th St"
        assert result["source"] == "nominatim"
        assert result["confidence"] >= 0.6

    asyncio.run(_run())


def test_nominatim_returns_none_when_no_results():
    async def _run():
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="[]", headers={"content-type": "application/json"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await search_nominatim(client, "NonExistentCorp123", "nope.com")

        assert result is None

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Full fallback_search: Places key absent → falls through to Nominatim
# ---------------------------------------------------------------------------

def test_fallback_search_uses_nominatim_when_no_places_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "")

    async def _run():
        nom_response = json.dumps([{
            "display_name": "Automattic, 60 29th St, San Francisco, CA, USA",
            "address": {
                "house_number": "60",
                "road": "29th St",
                "city": "San Francisco",
                "state": "California",
                "country": "United States",
                "postcode": "94110",
            },
        }])

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=nom_response, headers={"content-type": "application/json"})

        lock = asyncio.Lock()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await fallback_search(client, "Automattic", "https://automattic.com", lock)

        assert result is not None
        assert result["source"] == "nominatim"
        assert result["city"] == "San Francisco"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Full process() uses Nominatim when Gemini finds no address
# ---------------------------------------------------------------------------

def test_process_falls_back_to_nominatim_when_no_website_address(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "")

    async def _run():
        def http_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "nominatim.openstreetmap.org" in url:
                return httpx.Response(
                    200,
                    text=json.dumps([{
                        "display_name": "Canva Pty Ltd, 110 Kippax St, Surry Hills, NSW 2010, Australia",
                        "address": {
                            "house_number": "110",
                            "road": "Kippax St",
                            "city": "Surry Hills",
                            "state": "New South Wales",
                            "country": "Australia",
                            "postcode": "2010",
                        },
                    }]),
                    headers={"content-type": "application/json"},
                )
            # All other URLs: return a minimal HTML page (no address)
            return httpx.Response(
                200,
                text="<html><body><h1>Canva - Design Tool</h1></body></html>",
                headers={"content-type": "text/html"},
            )

        # Gemini mock: always returns null address
        empty_gemini_response = json.dumps({
            "company_name": "Canva",
            "address": None, "city": None, "state": None,
            "country": None, "pincode": None,
            "multiple_locations": False, "headquarters_marked": False,
            "source_url": None, "evidence": None, "confidence": 0.0,
        })
        gemini_client = MagicMock()
        gemini_client.aio.models.generate_content = AsyncMock(
            return_value=MagicMock(text=empty_gemini_response)
        )

        limiter = ConcurrencyLimiter(5, 3)
        rpm_pacer = RpmPacer()
        nominatim_lock = asyncio.Lock()
        cache: dict = {}

        async with httpx.AsyncClient(transport=httpx.MockTransport(http_handler)) as http_client:
            result = await process(
                "https://canva.com",
                http_client,
                gemini_client,
                limiter,
                rpm_pacer,
                nominatim_lock,
                cache,
            )

        assert result["source"] == "nominatim"
        assert result["city"] == "Surry Hills"
        assert result["country"] == "Australia"
        assert result["status"] == "ok"
        assert compute_needs_review(result) is False

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Source column is "website" when Gemini finds an address
# ---------------------------------------------------------------------------

def test_process_marks_source_as_website_when_gemini_finds_address():
    async def _run():
        def http_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                text='<html><body><p>Automattic, 60 29th Street #343, San Francisco, CA 94110</p></body></html>',
                headers={"content-type": "text/html"},
            )

        website_gemini_response = json.dumps({
            "company_name": "Automattic",
            "address": "60 29th Street #343",
            "city": "San Francisco",
            "state": "CA",
            "country": "US",
            "pincode": "94110",
            "multiple_locations": False,
            "headquarters_marked": False,
            "source_url": "https://automattic.com",
            "evidence": "Automattic, 60 29th Street #343, San Francisco, CA 94110",
            "confidence": 0.95,
        })
        gemini_client = MagicMock()
        gemini_client.aio.models.generate_content = AsyncMock(
            return_value=MagicMock(text=website_gemini_response)
        )

        limiter = ConcurrencyLimiter(5, 3)
        rpm_pacer = RpmPacer()
        nominatim_lock = asyncio.Lock()
        cache: dict = {}

        async with httpx.AsyncClient(transport=httpx.MockTransport(http_handler)) as http_client:
            result = await process(
                "https://automattic.com",
                http_client,
                gemini_client,
                limiter,
                rpm_pacer,
                nominatim_lock,
                cache,
            )

        assert result["source"] == "website"
        assert result["address"] == "60 29th Street #343"
        assert result["status"] == "ok"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. RPM pacer: never exceeds the configured RPM limit
# ---------------------------------------------------------------------------

def test_rpm_pacer_does_not_exceed_limit():
    async def _run():
        pacer = RpmPacer(rpm_limit=5, window=1.0)
        timestamps = []

        async def task():
            await pacer.wait()
            timestamps.append(time.monotonic())

        # Fire 10 tasks; with a 5-rpm limit over 1-second window we expect
        # the first 5 to pass quickly and the rest to be delayed.
        await asyncio.gather(*(task() for _ in range(10)))

        # Check: within any 1-second window, at most 5 calls happened
        for i, t in enumerate(timestamps):
            in_window = sum(1 for t2 in timestamps if 0 <= t2 - t < 1.0)
            assert in_window <= 5 + 1, (  # +1 for floating point slop
                f"RPM exceeded at index {i}: {in_window} calls in 1s window"
            )

    asyncio.run(_run())
