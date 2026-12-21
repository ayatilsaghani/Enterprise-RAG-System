import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("expected", type=int)
    args = parser.parse_args()

    with args.report.open(encoding="utf-8-sig", newline="") as file:
        results = list(csv.DictReader(file))

    total = len(results)
    failures = sum(row.get("success", "").lower() != "true" for row in results)

    print(f"Total requests: {total}")
    print(f"Failed requests: {failures}")

    if total != args.expected or failures:
        raise SystemExit("Performance Quality Gate: FAILED")

    print("Performance Quality Gate: PASSED")


if __name__ == "__main__":
    main()
