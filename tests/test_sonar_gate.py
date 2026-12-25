import pytest

from performance_tests.validate_sonar import validate


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"coverage": 79.9},
        {"duplicated_lines_density": 3.1},
        {"bugs": 1},
        {"vulnerabilities": 1},
        {"coverage": None},
    ],
)
def test_sonar_thresholds(change):
    values = {
        "coverage": 80,
        "duplicated_lines_density": 3,
        "bugs": 0,
        "vulnerabilities": 0,
        **change,
    }
    measures = [
        {"metric": key, "value": str(value)}
        for key, value in values.items()
        if value is not None
    ]
    report = {"component": {"measures": measures}}
    if change:
        with pytest.raises(SystemExit, match=next(iter(change))):
            validate(report)
    else:
        validate(report)
