"""
Benchmark Evaluation Script (Phase 2)
-------------------------------------
Runs the extractor on a 20-website benchmark file (or scores an existing output
Excel file) and reports accuracy separately for:
  - city
  - state
  - country
  - full address
  - correct null results

Ground-truth labeling conventions in benchmark_20.csv:
  - Leave correct_address, city, state, country blank if you haven't labeled a row yet.
  - To mark a row as "expected null" (company has NO address on its website),
    enter NULL (or NONE) in correct_address.

Usage:
    python3 evaluate_benchmark.py benchmark_20.csv
    python3 evaluate_benchmark.py benchmark_20.csv --predictions benchmark_20_with_location.xlsx
"""

import argparse
import asyncio
import re
from typing import Optional

import pandas as pd

from find_company_location import (
    DOMAIN_CONCURRENCY_LIMIT,
    GLOBAL_CONCURRENCY_LIMIT,
    compute_needs_review,
    domain_of,
    normalize,
    run,
)

NULL_MARKERS = {"null", "none", "n/a", "na", "no address"}

COUNTRY_ALIASES = {
    "us": "united states",
    "usa": "united states",
    "u.s.": "united states",
    "u.s.a.": "united states",
    "united states of america": "united states",
    "uk": "united kingdom",
    "gb": "united kingdom",
    "great britain": "united kingdom",
    "sg": "singapore",
    "in": "india",
    "au": "australia",
    "ca": "canada",
    "de": "germany",
    "cz": "czech republic",
    "czechia": "czech republic",
    "se": "sweden",
}

US_STATE_ABBR = {
    "ca": "california",
    "ny": "new york",
    "tx": "texas",
    "wa": "washington",
    "ma": "massachusetts",
    "il": "illinois",
    "co": "colorado",
    "ga": "georgia",
    "fl": "florida",
    "de": "delaware",
    "va": "virginia",
    "nc": "north carolina",
}


def _clean_str(val) -> Optional[str]:
    """Return stripped string or None if empty/NaN."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    return s


def _norm_text(val: Optional[str]) -> str:
    """Lowercase and normalize punctuation/whitespace for forgiving comparison."""
    if not val:
        return ""
    s = re.sub(r"[.,#]+", " ", val.lower())
    return re.sub(r"\s+", " ", s).strip()


def _norm_country(val: Optional[str]) -> str:
    s = _norm_text(val)
    return COUNTRY_ALIASES.get(s, s)


def _norm_state(val: Optional[str]) -> str:
    s = _norm_text(val)
    return US_STATE_ABBR.get(s, s)


def _addresses_match(expected: Optional[str], predicted: Optional[str]) -> bool:
    """Compare full street addresses ignoring punctuation and minor formatting."""
    e = _norm_text(expected)
    p = _norm_text(predicted)
    if not e or not p:
        return False
    return e == p or e in p or p in e


def score_predictions(df: pd.DataFrame) -> dict:
    """
    Compute accuracy separately for city, state, country, full_address, and
    correct null results on rows where ground truth has been filled in.
    """
    metrics = {
        "city": {"correct": 0, "total": 0},
        "state": {"correct": 0, "total": 0},
        "country": {"correct": 0, "total": 0},
        "full_address": {"correct": 0, "total": 0},
        "correct_null": {"correct": 0, "total": 0},
    }
    mismatches = []

    for _, row in df.iterrows():
        exp_addr_raw = _clean_str(row.get("correct_address"))
        exp_city = _clean_str(row.get("city"))
        exp_state = _clean_str(row.get("state"))
        exp_country = _clean_str(row.get("country"))

        # Identify predicted columns (may collide with ground truth 'city'/'state'/'country'
        # if merged side by side with _pred suffix, or single table in tests)
        pred_addr = _clean_str(row.get("pred_address", row.get("address")))
        pred_city = _clean_str(row.get("pred_city"))
        pred_state = _clean_str(row.get("pred_state"))
        pred_country = _clean_str(row.get("pred_country"))

        is_expected_null = bool(exp_addr_raw and exp_addr_raw.lower() in NULL_MARKERS)

        # Skip rows where the user has not provided any ground truth yet
        if not any([exp_addr_raw, exp_city, exp_state, exp_country]):
            continue

        row_failed = False
        if is_expected_null:
            metrics["correct_null"]["total"] += 1
            if pred_addr is None:
                metrics["correct_null"]["correct"] += 1
            else:
                row_failed = True
        else:
            if exp_addr_raw:
                metrics["full_address"]["total"] += 1
                if _addresses_match(exp_addr_raw, pred_addr):
                    metrics["full_address"]["correct"] += 1
                else:
                    row_failed = True

            if exp_city:
                metrics["city"]["total"] += 1
                if _norm_text(exp_city) == _norm_text(pred_city):
                    metrics["city"]["correct"] += 1
                else:
                    row_failed = True

            if exp_state:
                metrics["state"]["total"] += 1
                if _norm_state(exp_state) == _norm_state(pred_state):
                    metrics["state"]["correct"] += 1
                else:
                    row_failed = True

            if exp_country:
                metrics["country"]["total"] += 1
                if _norm_country(exp_country) == _norm_country(pred_country):
                    metrics["country"]["correct"] += 1
                else:
                    row_failed = True

        if row_failed:
            mismatches.append({
                "website": row.get("website"),
                "expected_address": exp_addr_raw,
                "predicted_address": pred_addr,
                "expected_city": exp_city,
                "predicted_city": pred_city,
                "expected_state": exp_state,
                "predicted_state": pred_state,
                "expected_country": exp_country,
                "predicted_country": pred_country,
                "status": row.get("status"),
                "error": row.get("error"),
            })

    summary = {}
    for field, counts in metrics.items():
        total = counts["total"]
        correct = counts["correct"]
        pct = round((correct / total) * 100, 1) if total > 0 else None
        summary[field] = {"correct": correct, "total": total, "accuracy_pct": pct}

    return {"metrics": summary, "mismatches": mismatches}


def run_benchmark(
    benchmark_file: str,
    predictions_file: Optional[str] = None,
    concurrency: int = GLOBAL_CONCURRENCY_LIMIT,
) -> pd.DataFrame:
    """Run extractor (or load existing predictions) and print benchmark report."""
    gt_df = (
        pd.read_csv(benchmark_file)
        if benchmark_file.lower().endswith(".csv")
        else pd.read_excel(benchmark_file)
    )

    if predictions_file:
        pred_df = (
            pd.read_csv(predictions_file)
            if predictions_file.lower().endswith(".csv")
            else pd.read_excel(predictions_file)
        )
    else:
        urls = [normalize(v) for v in gt_df["website"]]
        valid = [u for u in urls if u]
        print(
            f"Running benchmark on {len(valid)} websites "
            f"({len(set(map(domain_of, valid)))} unique domains)..."
        )
        raw_results = asyncio.run(run(valid, concurrency, DOMAIN_CONCURRENCY_LIMIT))
        res_iter = iter(raw_results)

        pred_rows = []
        for u in urls:
            r = next(res_iter) if u else {"status": "empty_row"}
            r["needs_review"] = compute_needs_review(r)
            pred_rows.append(r)

        pred_df = pd.DataFrame(pred_rows)
        out_df = pd.concat(
            [
                gt_df.reset_index(drop=True),
                pred_df[
                    [
                        "company_name",
                        "address",
                        "city",
                        "state",
                        "country",
                        "pincode",
                        "multiple_locations",
                        "source_url",
                        "evidence",
                        "confidence",
                        "status",
                        "error",
                        "needs_review",
                    ]
                ].rename(
                    columns={
                        "city": "pred_city",
                        "state": "pred_state",
                        "country": "pred_country",
                        "address": "pred_address",
                    }
                ),
            ],
            axis=1,
        )
        out_path = benchmark_file.rsplit(".", 1)[0] + "_with_location.xlsx"
        out_df.to_excel(out_path, index=False)
        print(f"Saved predictions to {out_path}")
        merged = out_df
    if predictions_file:
        # Align columns when reading from an existing Excel output
        rename_map = {}
        if "pred_address" not in pred_df.columns and "address" in pred_df.columns:
            rename_map["address"] = "pred_address"
        if "pred_city" not in pred_df.columns and "city.1" in pred_df.columns:
            rename_map["city.1"] = "pred_city"
        if "pred_state" not in pred_df.columns and "state.1" in pred_df.columns:
            rename_map["state.1"] = "pred_state"
        if "pred_country" not in pred_df.columns and "country.1" in pred_df.columns:
            rename_map["country.1"] = "pred_country"
        pred_df = pred_df.rename(columns=rename_map)
        merged = gt_df.copy()
        for col in [
            "company_name", "pred_address", "pred_city", "pred_state", "pred_country",
            "pincode", "multiple_locations", "source_url", "evidence", "confidence",
            "status", "error", "needs_review",
        ]:
            if col in pred_df.columns:
                merged[col] = pred_df[col]

    # Print extraction summary
    total = len(merged)
    ok_count = int((merged["status"] == "ok").sum())
    addr_found = int(merged["pred_address"].notna().sum())
    review_count = int(merged["needs_review"].sum())
    failed_rows = merged[merged["status"] != "ok"]

    print("\n=== EXTRACTION SUMMARY ===")
    print(f"Total websites   : {total}")
    print(f"Status OK        : {ok_count}/{total}")
    print(f"Address found    : {addr_found}/{total}")
    print(f"Needs review     : {review_count}/{total}")

    if not failed_rows.empty:
        print("\n=== FAILED / NO-CONTENT ROWS ===")
        for _, r in failed_rows.iterrows():
            print(f"  - {r['website']} | status={r['status']} | error={r.get('error', '')}")

    # Score against ground truth if any rows are labeled
    report = score_predictions(merged)
    print("\n=== ACCURACY REPORT ===")
    any_labeled = any(v["total"] > 0 for v in report["metrics"].values())
    if not any_labeled:
        print(
            "No ground-truth labels filled in yet (correct_address/city/state/country are empty).\n"
            "Fill in the ground-truth columns in benchmark_20.csv (use 'NULL' for sites with no address)\n"
            "and run: python3 evaluate_benchmark.py benchmark_20.csv --predictions benchmark_20_with_location.xlsx"
        )
    else:
        for field, stats in report["metrics"].items():
            pct_str = f"{stats['accuracy_pct']}%" if stats["accuracy_pct"] is not None else "N/A (0 labeled)"
            print(f"  {field:14s}: {stats['correct']}/{stats['total']} ({pct_str})")
        if report["mismatches"]:
            print("\n=== MISMATCHED ROWS ===")
            for m in report["mismatches"]:
                print(f"  - {m['website']}: expected={m['expected_address']} | got={m['predicted_address']}")

    return merged


def main():
    p = argparse.ArgumentParser(description="Run and score the 20-website location benchmark.")
    p.add_argument("benchmark_file", nargs="?", default="benchmark_20.csv")
    p.add_argument("--predictions", help="Optional existing predictions file to score without calling API")
    p.add_argument("--concurrency", type=int, default=GLOBAL_CONCURRENCY_LIMIT)
    args = p.parse_args()
    run_benchmark(args.benchmark_file, args.predictions, args.concurrency)


if __name__ == "__main__":
    main()
