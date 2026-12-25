import shutil
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = yaml.load(
    (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8-sig"),
    Loader=yaml.BaseLoader,
)
JOBS = WORKFLOW["jobs"]


def test_pipeline_dependencies():
    assert {name: job.get("needs") for name, job in JOBS.items()} == {
        "quality": None,
        "tests": None,
        "sonarqube": ["quality", "tests"],
        "training": "sonarqube",
        "performance": "training",
        "deploy": "performance",
    }
    for job in JOBS.values():
        assert job.get("continue-on-error", "false") == "false"
        for step in job["steps"]:
            assert step.get("continue-on-error", "false") == "false"


def test_deploy_is_restricted_to_main():
    assert WORKFLOW["on"]["push"]["branches"] == ["main"]
    assert WORKFLOW["on"]["workflow_dispatch"]["inputs"]["deploy"]["default"] == "false"
    assert JOBS["deploy"]["if"] == (
        "github.ref == 'refs/heads/main' && (github.event_name == 'push' || inputs.deploy)"
    )
    assert WORKFLOW["permissions"] == {"contents": "read"}
    assert [
        name
        for name, job in JOBS.items()
        if job.get("permissions", {}).get("id-token") == "write"
    ] == ["deploy"]


def test_deploy_reuses_tested_image():
    steps = JOBS["deploy"]["steps"]
    commands = "\n".join(step.get("run", "") for step in steps)
    assert "docker build" not in commands
    assert commands.index("docker load") < commands.index("docker push")
    assert "EXPECTED_IMAGE_ID" in commands
    assert any(
        step.get("if", "").startswith("always()")
        and "access-restriction remove" in step.get("run", "")
        for step in steps
    )


def test_jmeter_matches_tp():
    plan = ElementTree.parse(ROOT / "performance_tests/query_load_test.jmx")
    for key, expected in {
        "ThreadGroup.num_threads": "20",
        "ThreadGroup.ramp_time": "5",
        "LoopController.loops": "10",
        "HTTPSampler.method": "POST",
        "HTTPSampler.path": "/query",
    }.items():
        assert plan.findtext(f".//*[@name='{key}']") == expected
    assert any(
        "query.jtl 200 500" in step.get("run", "")
        for step in JOBS["performance"]["steps"]
    )


def test_bash_syntax():
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    bash = str(git_bash) if git_bash.exists() else shutil.which("bash")
    if not bash:
        pytest.skip("Bash unavailable on this workstation")
    for job, config in JOBS.items():
        for step in config["steps"]:
            if "run" in step:
                result = subprocess.run(
                    [bash, "--noprofile", "--norc", "-n"],
                    check=False,
                    input=step["run"],
                    text=True,
                    capture_output=True,
                )
                assert result.returncode == 0, (job, step.get("name"), result.stderr)
