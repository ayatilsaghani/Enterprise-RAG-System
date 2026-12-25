import sys

import pytest

from performance_tests.validate_jmeter import main


@pytest.mark.parametrize(
    "times,success,expected,passes",
    [
        ([500] * 19 + [900], "true", 20, True),
        ([500] * 18 + [501, 900], "true", 20, False),
        ([1], "false", 1, False),
        ([1], "true", 2, False),
        ([], "true", 0, False),
    ],
)
def test_gate(tmp_path, monkeypatch, times, success, expected, passes):
    report = tmp_path / "test.jtl"
    report.write_text(
        "elapsed,success\n" + "".join(f"{ms},{success}\n" for ms in times),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["gate", str(report), str(expected), "500"])
    if passes:
        main()
    else:
        with pytest.raises(SystemExit, match="FAILED"):
            main()


@pytest.mark.parametrize("failures", [2, 3])
def test_tp_error_rate(tmp_path, monkeypatch, failures):
    report = tmp_path / "tp.jtl"
    report.write_text(
        "elapsed,success\n"
        + "500,false\n" * failures
        + "500,true\n" * (200 - failures),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["gate", str(report), "200", "500"])
    if failures == 2:
        main()
    else:
        with pytest.raises(SystemExit, match="FAILED"):
            main()
