"""Check the TP thresholds on a fresh, single-analysis SonarQube instance."""

import json
import sys
from pathlib import Path

LIMITS = {
    "coverage": (80, 100),
    "duplicated_lines_density": (0, 3),
    "bugs": (0, 0),
    "vulnerabilities": (0, 0),
}


def validate(report):
    values = {
        item["metric"]: float(item["value"]) for item in report["component"]["measures"]
    }
    failed = []
    for key, (lower, upper) in LIMITS.items():
        value = values.get(key)
        print(f"{key}: {value} (expected {lower} to {upper})")
        if value is None or not lower <= value <= upper:
            failed.append(key)
    if failed:
        raise SystemExit("SonarQube gate failed: " + ", ".join(failed))


if __name__ == "__main__":
    validate(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
