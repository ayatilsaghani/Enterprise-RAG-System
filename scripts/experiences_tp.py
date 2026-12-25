"""Exercise CI rejection paths locally, without Groq or a deployment."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def verify(label, args, expected, marker):
    result = subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    log = result.stdout + result.stderr
    if result.returncode != expected or marker not in log:
        raise RuntimeError(f"{label} inattendu (code {result.returncode})\n{log}")
    print(f"{label} | code {expected} | {marker}")


def main():
    with TemporaryDirectory() as work:
        path = Path(work) / "test_exemple.py"
        path.write_text("import os\n", encoding="utf-8")
        verify("Ruff : import inutilisé", ["-m", "ruff", "check", str(path)], 1, "F401")
        path.write_text("total=1+2\n", encoding="utf-8")
        verify(
            "Black : format incorrect",
            ["-m", "black", "--check", str(path)],
            1,
            "would reformat",
        )
        path.write_text("def test_total():\n    assert 2 + 2 == 5\n", encoding="utf-8")
        args = ["-m", "pytest", "-q", str(path)]
        verify("Pytest : assertion fausse", args, 1, "1 failed")
        path.write_text("def test_total():\n    assert 2 + 2 == 4\n", encoding="utf-8")
        verify("Pytest : correction", args, 0, "1 passed")

        report = Path(work) / "sonar.json"
        for bugs in (1, 0):
            values = {
                "coverage": 80,
                "duplicated_lines_density": 3,
                "bugs": bugs,
                "vulnerabilities": 0,
            }
            measures = [{"metric": k, "value": str(v)} for k, v in values.items()]
            report.write_text(
                json.dumps({"component": {"measures": measures}}), encoding="utf-8"
            )
            verify(
                f"Rapport Sonar simulé : {bugs} bug",
                ["performance_tests/validate_sonar.py", str(report)],
                bugs,
                "gate failed: bugs" if bugs else "bugs: 0.0",
            )

        jtl = Path(work) / "test.jtl"
        for ms, errors, code in [(501, 0, 1), (500, 3, 1), (500, 2, 0)]:
            rows = [f"{ms},{i >= errors}" for i in range(200)]
            jtl.write_text("elapsed,success\n" + "\n".join(rows), encoding="utf-8")
            verify(
                f"JTL simulé : {ms} ms, {errors}/200 erreurs",
                ["performance_tests/validate_jmeter.py", str(jtl), "200", "500"],
                code,
                "FAILED" if code else "PASSED",
            )


if __name__ == "__main__":
    main()
