import argparse
import csv
from collections import Counter
from math import ceil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("expected", type=int)
    parser.add_argument("max_p95_ms", type=int)
    args = parser.parse_args()

    with args.report.open(encoding="utf-8-sig", newline="") as file:
        results = list(csv.DictReader(file))

    total = len(results)
    failures = sum(row.get("success", "").lower() != "true" for row in results)

    print(f"Total requests: {total}")
    print(f"Failed requests: {failures}")

    if not total or total != args.expected:
        raise SystemExit("Performance Quality Gate: FAILED")

    error_rate = failures / total
    print(f"Error rate: {error_rate:.2%} (limit: 1%)")
    failed_codes = Counter(
        row.get("responseCode", "unknown")
        for row in results
        if row.get("success", "").lower() != "true"
    )
    if failed_codes:
        print(
            "Failures by response code (200 indicates assertion failure):", failed_codes
        )

    elapsed = sorted(int(row["elapsed"]) for row in results)
    p95 = elapsed[ceil(total * 0.95) - 1]
    print(f"P95: {p95} ms (limit: {args.max_p95_ms} ms)")
    if error_rate > 0.01 or elapsed[0] < 0 or p95 > args.max_p95_ms:
        raise SystemExit("Performance Quality Gate: FAILED")

    print("Performance Quality Gate: PASSED")


if __name__ == "__main__":
    main()
