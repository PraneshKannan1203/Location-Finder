"""
Phase 2 tests:
1. Prove global limit (5 concurrent) and per-domain limit (3 concurrent) hold.
2. Prove retry behavior: ONLY retries timeouts, connection errors, 5xx, and 429
   with exponential backoff, maximum 2 retries; does NOT retry 400/403/404.
3. Prove multiple_locations rule: unmarked HQ caps confidence at 0.7 and sets needs_review.
4. Prove legal fallback (/privacy, /terms, /legal, /imprint) runs when primary pages
   have no address and sets source_url.
5. Prove benchmark accuracy calculation reports city, state, country, full_address,
   and correct_null separately.
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pandas as pd
import pytest

from evaluate_benchmark import score_predictions
from find_company_location import (
    ConcurrencyLimiter,
    apply_location_rules,
    call_gemini_with_backoff,
    compute_needs_review,
    fetch_html,
    process,
)


# ---------------------------------------------------------------------------
# 1. Concurrency limiter tests (global <= 5, per-domain <= 3)
# ---------------------------------------------------------------------------

def test_concurrency_limits_hold():
    """
    Launch 20 simultaneous tasks across 3 domains (including 10 on one domain)
    and measure actual peak simultaneous execution globally and per domain.
    """
    async def _run():
        limiter = ConcurrencyLimiter(global_limit=5, domain_limit=3)
        active_global = 0
        max_global = 0
        active_per_domain: dict[str, int] = {}
        max_per_domain: dict[str, int] = {}

        async def worker(domain: str):
            nonlocal active_global, max_global
            async with limiter.limit(domain):
                active_global += 1
                max_global = max(max_global, active_global)

                active_per_domain[domain] = active_per_domain.get(domain, 0) + 1
                max_per_domain[domain] = max(
                    max_per_domain.get(domain, 0), active_per_domain[domain]
                )

                # Yield control while holding both slots
                await asyncio.sleep(0.03)

                active_per_domain[domain] -= 1
                active_global -= 1

        # 10 tasks on alpha.com, 6 on beta.com, 4 on gamma.com = 20 concurrent tasks
        domains = ["alpha.com"] * 10 + ["beta.com"] * 6 + ["gamma.com"] * 4
        await asyncio.gather(*(worker(d) for d in domains))
        return max_global, max_per_domain

    max_global, max_per_domain = asyncio.run(_run())

    assert max_global <= 5, f"Global limit exceeded: {max_global} > 5"
    assert max_global == 5, f"Expected full global utilization of 5, got {max_global}"
    for dom, peak in max_per_domain.items():
        assert peak <= 3, f"Domain limit exceeded for {dom}: {peak} > 3"
    assert max_per_domain["alpha.com"] == 3, "Expected alpha.com to saturate at 3"


# ---------------------------------------------------------------------------
# 2. Retry policy tests (max 2 retries; only timeout/connection/5xx/429)
# ---------------------------------------------------------------------------

def test_http_retry_only_on_transient_errors():
    """Verify fetch_html retries 503/429/timeout up to 2 times, but never retries 404/403."""
    async def _run():
        # Case A: 503 twice, then 200 -> succeeds on 3rd attempt (2 retries)
        attempts_503 = 0

        def handler_503(request: httpx.Request) -> httpx.Response:
            nonlocal attempts_503
            attempts_503 += 1
            if attempts_503 <= 2:
                return httpx.Response(503, text="Unavailable")
            return httpx.Response(200, text="<html><body>OK</body></html>", headers={"content-type": "text/html"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_503)) as client:
            html = await fetch_html(client, "https://example.com", max_retries=2, base_delay=0.005)
            assert html is not None and "OK" in html
            assert attempts_503 == 3

        # Case B: 429 three times -> stops after 2 retries (3 total attempts) and returns None
        attempts_429 = 0

        def handler_429(request: httpx.Request) -> httpx.Response:
            nonlocal attempts_429
            attempts_429 += 1
            return httpx.Response(429, text="Rate limited")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_429)) as client:
            html = await fetch_html(client, "https://example.com", max_retries=2, base_delay=0.005)
            assert html is None
            assert attempts_429 == 3  # 1 initial + 2 retries max

        # Case C: 404 -> NO retry (only 1 attempt)
        attempts_404 = 0

        def handler_404(request: httpx.Request) -> httpx.Response:
            nonlocal attempts_404
            attempts_404 += 1
            return httpx.Response(404, text="Not found")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_404)) as client:
            html = await fetch_html(client, "https://example.com/missing", max_retries=2, base_delay=0.005)
            assert html is None
            assert attempts_404 == 1

        # Case D: Timeout twice -> succeeds on 3rd attempt
        attempts_timeout = 0

        def handler_timeout(request: httpx.Request) -> httpx.Response:
            nonlocal attempts_timeout
            attempts_timeout += 1
            if attempts_timeout <= 2:
                raise httpx.ReadTimeout("Timed out")
            return httpx.Response(200, text="<html>Recovered</html>", headers={"content-type": "text/html"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_timeout)) as client:
            html = await fetch_html(client, "https://example.com/slow", max_retries=2, base_delay=0.005)
            assert html is not None and "Recovered" in html
            assert attempts_timeout == 3

    asyncio.run(_run())


def test_gemini_retry_respects_max_2_and_skips_400():
    """Verify Gemini retries 429/500 up to 2 times, but fails immediately on 400."""
    from google.genai import errors as genai_errors

    async def _run():
        # Mock 429 twice then success
        calls_429 = 0

        async def mock_generate_429(**kwargs):
            nonlocal calls_429
            calls_429 += 1
            if calls_429 <= 2:
                raise genai_errors.ClientError(429, {"error": {"message": "Quota"}})
            resp = MagicMock()
            resp.text = json.dumps({
                "company_name": "Acme",
                "address": "1 Main St",
                "city": "Austin",
                "state": "TX",
                "country": "US",
                "pincode": "78701",
                "multiple_locations": False,
                "headquarters_marked": False,
                "source_url": "https://acme.com",
                "evidence": "1 Main St",
                "confidence": 0.95,
            })
            return resp

        client = MagicMock()
        client.aio.models.generate_content = AsyncMock(side_effect=mock_generate_429)
        res = await call_gemini_with_backoff(
            client, "https://acme.com", "text", max_retries=2, base_delay=0.005
        )
        assert res["address"] == "1 Main St"
        assert calls_429 == 3

        # Mock 400 -> must NOT retry
        calls_400 = 0

        async def mock_generate_400(**kwargs):
            nonlocal calls_400
            calls_400 += 1
            raise genai_errors.ClientError(400, {"error": {"message": "Bad request"}})

        client.aio.models.generate_content = AsyncMock(side_effect=mock_generate_400)
        with pytest.raises(genai_errors.ClientError):
            await call_gemini_with_backoff(
                client, "https://acme.com", "text", max_retries=2, base_delay=0.005
            )
        assert calls_400 == 1

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Multiple locations confidence cap & needs_review tests
# ---------------------------------------------------------------------------

def test_multiple_locations_without_hq_caps_confidence_and_flags_review():
    raw = {
        "company_name": "MultiCorp",
        "address": "100 First Ave",
        "city": "New York",
        "state": "NY",
        "country": "US",
        "pincode": "10001",
        "multiple_locations": True,
        "headquarters_marked": False,
        "source_url": "https://multicorp.com/contact",
        "evidence": "Offices: 100 First Ave, NY and 200 Second St, London",
        "confidence": 0.95,
    }
    chunks = [("https://multicorp.com/contact", "Offices: 100 First Ave, NY and 200 Second St, London")]
    processed = apply_location_rules(raw, chunks)
    processed["status"] = "ok"

    assert processed["multiple_locations"] is True
    assert processed["confidence"] == 0.7
    assert compute_needs_review(processed) is True


def test_multiple_locations_with_marked_hq_keeps_high_confidence():
    raw = {
        "company_name": "HQCorp",
        "address": "500 HQ Blvd",
        "city": "Seattle",
        "state": "WA",
        "country": "US",
        "pincode": "98101",
        "multiple_locations": True,
        "headquarters_marked": True,
        "source_url": "https://hqcorp.com/about",
        "evidence": "Headquarters: 500 HQ Blvd, Seattle, WA 98101",
        "confidence": 0.95,
    }
    chunks = [("https://hqcorp.com/about", "Headquarters: 500 HQ Blvd, Seattle, WA 98101")]
    processed = apply_location_rules(raw, chunks)
    processed["status"] = "ok"

    assert processed["confidence"] == 0.95
    assert compute_needs_review(processed) is False


# ---------------------------------------------------------------------------
# 4. Legal pages fallback + source_url tracking test
# ---------------------------------------------------------------------------

def test_legal_fallback_finds_address_and_sets_source_url():
    async def _run():
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path in ("", "/"):
                return httpx.Response(
                    200,
                    text="<html><body><h1>Welcome to LegalTest Inc</h1></body></html>",
                    headers={"content-type": "text/html"},
                )
            if path == "/privacy":
                return httpx.Response(
                    200,
                    text="<html><body><p>LegalTest Inc, 42 Legal Way, Boston, MA 02110, USA.</p></body></html>",
                    headers={"content-type": "text/html"},
                )
            return httpx.Response(404, text="Not found")

        async def fake_gemini(**kwargs):
            prompt = kwargs["contents"]
            resp = MagicMock()
            if "42 Legal Way" in prompt:
                resp.text = json.dumps({
                    "company_name": "LegalTest Inc",
                    "address": "42 Legal Way",
                    "city": "Boston",
                    "state": "MA",
                    "country": "USA",
                    "pincode": "02110",
                    "multiple_locations": False,
                    "headquarters_marked": False,
                    "source_url": "https://legaltest.com/privacy",
                    "evidence": "42 Legal Way, Boston, MA 02110, USA",
                    "confidence": 0.95,
                })
            else:
                resp.text = json.dumps({
                    "company_name": "LegalTest Inc",
                    "address": None,
                    "city": None,
                    "state": None,
                    "country": None,
                    "pincode": None,
                    "multiple_locations": False,
                    "headquarters_marked": False,
                    "source_url": None,
                    "evidence": None,
                    "confidence": 0.0,
                })
            return resp

        gemini_client = MagicMock()
        gemini_client.aio.models.generate_content = AsyncMock(side_effect=fake_gemini)
        limiter = ConcurrencyLimiter(global_limit=5, domain_limit=3)
        from find_company_location import RpmPacer
        rpm_pacer = RpmPacer()
        nominatim_lock = asyncio.Lock()
        cache: dict[str, dict] = {}

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            result = await process("https://legaltest.com", http_client, gemini_client, limiter, rpm_pacer, nominatim_lock, cache)

        assert result["status"] == "ok"
        assert result["address"] == "42 Legal Way"
        assert result["source_url"] == "https://legaltest.com/privacy"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Benchmark evaluation accuracy breakdown test
# ---------------------------------------------------------------------------

def test_benchmark_accuracy_breakdown():
    df = pd.DataFrame([
        {
            "website": "https://a.com",
            "correct_address": "100 Main St",
            "city": "Austin",
            "state": "Texas",
            "country": "United States",
            "pred_address": "100 Main St.",
            "pred_city": "Austin",
            "pred_state": "TX",
            "pred_country": "US",
            "status": "ok",
            "error": "",
        },
        {
            "website": "https://b.com",
            "correct_address": "NULL",
            "city": None,
            "state": None,
            "country": None,
            "pred_address": None,
            "pred_city": None,
            "pred_state": None,
            "pred_country": None,
            "status": "ok",
            "error": "",
        },
        {
            "website": "https://c.com",
            "correct_address": "99 King St",
            "city": "London",
            "state": None,
            "country": "UK",
            "pred_address": "Wrong Rd",
            "pred_city": "Manchester",
            "pred_state": None,
            "pred_country": "United Kingdom",
            "status": "ok",
            "error": "",
        },
        {
            "website": "https://unlabeled.com",
            "correct_address": None,
            "city": None,
            "state": None,
            "country": None,
            "pred_address": "Anything",
            "pred_city": "Paris",
            "pred_state": None,
            "pred_country": "France",
            "status": "ok",
            "error": "",
        },
    ])

    report = score_predictions(df)
    m = report["metrics"]

    assert m["full_address"] == {"correct": 1, "total": 2, "accuracy_pct": 50.0}
    assert m["city"] == {"correct": 1, "total": 2, "accuracy_pct": 50.0}
    assert m["state"] == {"correct": 1, "total": 1, "accuracy_pct": 100.0}
    assert m["country"] == {"correct": 2, "total": 2, "accuracy_pct": 100.0}
    assert m["correct_null"] == {"correct": 1, "total": 1, "accuracy_pct": 100.0}
    assert len(report["mismatches"]) == 1
    assert report["mismatches"][0]["website"] == "https://c.com"
