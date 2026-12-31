"""Run a fresh SonarQube gate on loopback, preserving existing Docker services."""

import base64
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
KEY = "enterprise-rag-system"
REPORT = ROOT / "sonar-measures.json"


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def analyze(url):
    client = build_opener(ProxyHandler({}))

    def api(endpoint, auth=None, **fields):
        data = urlencode(fields).encode() if fields else None
        request = Request(url + "/api/" + endpoint, data=data)
        if auth:
            encoded = base64.b64encode(auth.encode()).decode()
            request.add_header("Authorization", "Basic " + encoded)
        with client.open(request, timeout=15) as response:
            return json.loads(response.read() or b"{}")

    for _ in range(90):
        try:
            if api("system/status")["status"] == "UP":
                break
        except (OSError, ValueError):
            pass
        time.sleep(4)
    else:
        raise TimeoutError("SonarQube indisponible. Vérifier les ressources Docker.")

    password = "LocalAa1!" + secrets.token_hex(24)
    api(
        "users/change_password",
        "admin:admin",
        login="admin",
        previousPassword="admin",
        password=password,
    )
    token = api("user_tokens/generate", "admin:" + password, name="local")["token"]
    subprocess.run(
        [
            str(Path(sys.executable).with_name("pysonar.exe")),
            "--sonar-host-url=" + url,
            "--sonar-project-key=" + KEY,
        ],
        env=dict(os.environ, SONAR_TOKEN=token, SONAR_HOST_URL=url),
        check=True,
    )
    report = api(
        "measures/component?component="
        + KEY
        + "&metricKeys=coverage,bugs,vulnerabilities,duplicated_lines_density",
        token + ":",
    )
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    subprocess.run(
        [sys.executable, "performance_tests/validate_sonar.py", str(REPORT)],
        check=True,
    )


def main():
    os.chdir(ROOT)
    for path in ("coverage.xml", "pytest-report.xml"):
        if not Path(path).is_file():
            raise SystemExit("Exécuter la tâche TP - Pytest avant SonarQube.")
    print("Démarrage de SonarQube temporaire…", flush=True)
    container = docker(
        "run",
        "-d",
        "--ulimit",
        "nofile=131072:131072",
        "-p",
        "127.0.0.1::9000",
        "sonarqube:community",
    )
    try:
        address = docker("port", container, "9000/tcp")
        if not address.startswith("127.0.0.1:"):
            raise RuntimeError("Port Docker local attendu")
        analyze("http://" + address)
    finally:
        docker("rm", "-fv", container)


if __name__ == "__main__":
    main()
