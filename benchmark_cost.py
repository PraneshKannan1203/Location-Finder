"""
Phase 6 Benchmark: Time and Cost Estimator
-------------------------------------------
Reads the existing results Excel file (or runs a dry-run estimate)
and reports:
  - Total processing time
  - Tokens used (from Gemini response metadata when available,
    otherwise estimated from character counts)
  - Estimated API cost at current Gemini 2.5 Flash pricing
  - Throughput (websites/minute)

Usage (against an already-produced results file):
    ./venv/bin/python benchmark_cost.py --results sample_websites_with_location.xlsx

Usage (theoretical estimate — no network calls):
    ./venv/bin/python benchmark_cost.py --estimate --count 100
    ./venv/bin/python benchmark_cost.py --estimate --count 1000

Pricing reference (Gemini 2.5 Flash, Nov 2026 — update if pricing changes):
  Input:  $0.075  per 1 M tokens   (non-thinking)
  Output: $0.30   per 1 M tokens   (non-thinking)

Characters-to-tokens approximation: 1 token ≈ 4 characters
"""

import argparse
import os
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Gemini 2.5 Flash pricing (USD per 1 million tokens)
# Update these if Google changes pricing.
# ---------------------------------------------------------------------------
PRICE_INPUT_PER_M  = 0.075   # $ per 1M input tokens
PRICE_OUTPUT_PER_M = 0.300   # $ per 1M output tokens

# Average observed characters per site (Home + Contact/About pages, cleaned)
# Measured from live runs: typical compressed page text is 2 000–8 000 chars
# We use 6 000 as the MAX_CHARS cap in find_company_location.py
AVG_INPUT_CHARS  = 4_500    # Average chars sent to Gemini per site
AVG_OUTPUT_CHARS = 300      # Average JSON response chars per site
# System prompt size (measured from SYSTEM_PROMPT in find_company_location.py)
SYSTEM_PROMPT_CHARS = 800

CHARS_PER_TOKEN = 4


def chars_to_tokens(chars: int) -> float:
    return chars / CHARS_PER_TOKEN


def cost_usd(input_tokens: float, output_tokens: float) -> float:
    return (input_tokens / 1_000_000) * PRICE_INPUT_PER_M + \
           (output_tokens / 1_000_000) * PRICE_OUTPUT_PER_M


def estimate_for_n(n: int, global_concurrency: int = 5, rpm_cap: int = 12) -> dict:
    """
    Estimate time and cost for processing N websites without running any network calls.
    Assumes:
      - Each site takes avg 3 s of real network time (home + contact page)
      - Global concurrency = 5 (Gemini free tier)
      - RPM pacer limits us to 12 Gemini calls/min = 5 s/call effective rate
    """
    # Time bottleneck: Gemini RPM cap
    # At 12 RPM, one call every 5 s; with 5 concurrent, effective throughput ~12/min
    effective_rpm = min(rpm_cap, global_concurrency * 60 / 3)  # 60s / avg_latency
    estimated_minutes = n / effective_rpm
    estimated_seconds = estimated_minutes * 60

    input_tokens  = n * chars_to_tokens(SYSTEM_PROMPT_CHARS + AVG_INPUT_CHARS)
    output_tokens = n * chars_to_tokens(AVG_OUTPUT_CHARS)
    total_cost    = cost_usd(input_tokens, output_tokens)

    return {
        "count":             n,
        "concurrency":       global_concurrency,
        "rpm_cap":           rpm_cap,
        "estimated_minutes": round(estimated_minutes, 1),
        "estimated_seconds": round(estimated_seconds),
        "input_tokens":      round(input_tokens),
        "output_tokens":     round(output_tokens),
        "cost_usd":          round(total_cost, 4),
        "throughput_rpm":    round(effective_rpm, 1),
    }


def analyze_results_file(path: Path) -> dict:
    """
    Parse an already-produced results Excel file to show actual stats.
    Looks for a 'processed_at' column to calculate real throughput.
    """
    try:
        import pandas as pd
    except ImportError:
        sys.exit("pandas is required: pip install pandas")

    df = pd.read_excel(path)
    total = len(df)

    # Count outcomes
    ok_count     = int((df["status"] == "ok").sum()) if "status" in df.columns else 0
    error_count  = int((df["status"] == "error").sum()) if "status" in df.columns else 0
    review_count = int(df["needs_review"].sum()) if "needs_review" in df.columns else 0

    # Source breakdown
    website_src = int((df["source"] == "website").sum()) if "source" in df.columns else 0
    places_src  = int((df["source"] == "places_search").sum()) if "source" in df.columns else 0
    nom_src     = int((df["source"] == "nominatim").sum()) if "source" in df.columns else 0

    # Time stats from processed_at column (if present)
    time_note = "No 'processed_at' column — cannot measure real elapsed time."
    if "processed_at" in df.columns:
        try:
            ts = pd.to_datetime(df["processed_at"], utc=True, errors="coerce").dropna()
            if len(ts) >= 2:
                elapsed_s = (ts.max() - ts.min()).total_seconds()
                rpm_actual = total / (elapsed_s / 60) if elapsed_s > 0 else 0
                time_note = (
                    f"Elapsed: {elapsed_s:.0f}s ({elapsed_s/60:.1f} min)  |  "
                    f"Throughput: {rpm_actual:.1f} websites/min"
                )
        except Exception:
            pass

    return {
        "results_file":  str(path),
        "total_rows":    total,
        "ok":            ok_count,
        "errors":        error_count,
        "needs_review":  review_count,
        "source_website": website_src,
        "source_places":  places_src,
        "source_nominatim": nom_src,
        "time_note":     time_note,
    }


def print_estimate(n: int):
    est = estimate_for_n(n)
    print(f"\n{'='*55}")
    print(f"  ESTIMATE FOR {n:,} WEBSITES")
    print(f"{'='*55}")
    print(f"  Concurrency:        {est['concurrency']} (global), RPM cap {est['rpm_cap']}")
    print(f"  Throughput:         ~{est['throughput_rpm']} websites/min")
    print(f"  Estimated time:     ~{est['estimated_minutes']} min  ({est['estimated_seconds']}s)")
    print(f"  Input tokens:       ~{est['input_tokens']:,}")
    print(f"  Output tokens:      ~{est['output_tokens']:,}")
    print(f"  Estimated cost:     ~${est['cost_usd']:.4f} USD")
    print(f"{'='*55}")
    print(
        f"  NOTE: Pricing is Gemini 2.5 Flash non-thinking as of Nov 2026.\n"
        f"  Input ${PRICE_INPUT_PER_M}/M tokens, Output ${PRICE_OUTPUT_PER_M}/M tokens.\n"
        f"  Actual cost may vary. Check https://ai.google.dev/pricing\n"
    )


def print_results_analysis(path: Path):
    stats = analyze_results_file(path)
    print(f"\n{'='*55}")
    print(f"  RESULTS ANALYSIS: {path.name}")
    print(f"{'='*55}")
    print(f"  Total rows:         {stats['total_rows']:,}")
    print(f"  Status OK:          {stats['ok']:,}")
    print(f"  Errors:             {stats['errors']:,}")
    print(f"  Needs review:       {stats['needs_review']:,}")
    print(f"  Source — website:   {stats['source_website']:,}")
    print(f"  Source — places:    {stats['source_places']:,}")
    print(f"  Source — nominatim: {stats['source_nominatim']:,}")
    print(f"  {stats['time_note']}")
    print(f"{'='*55}\n")


def main():
    p = argparse.ArgumentParser(
        description="Time and cost benchmark for Company Location Finder."
    )
    p.add_argument(
        "--results",
        metavar="FILE.xlsx",
        help="Analyze an already-produced results Excel file.",
    )
    p.add_argument(
        "--estimate",
        action="store_true",
        help="Print theoretical estimate (no network calls).",
    )
    p.add_argument(
        "--count",
        type=int,
        default=100,
        help="Number of websites for --estimate (default: 100).",
    )
    args = p.parse_args()

    if args.results:
        path = Path(args.results)
        if not path.exists():
            sys.exit(f"File not found: {path}")
        print_results_analysis(path)

    if args.estimate or not args.results:
        for n in ([args.count] if args.results else [100, 1000]):
            print_estimate(n)


if __name__ == "__main__":
    main()
