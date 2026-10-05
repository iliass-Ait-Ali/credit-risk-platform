"""Exercise the supported portable flow against a running stack.

Default: the development Compose stack (API on :8000, dashboard on :8501).
Production stack behind the reverse proxy:

    python scripts/docker_smoke.py --base-url https://example.org --user demo --password ...
    python scripts/docker_smoke.py --base-url https://localhost --insecure \n        --user demo --password ...
"""

from __future__ import annotations

import argparse
import base64
import json
import ssl
import time
import urllib.request
from pathlib import Path


class Client:
    def __init__(self, api: str, dashboard: str, auth: str | None, insecure: bool) -> None:
        self.api = api.rstrip("/")
        self.dashboard = dashboard.rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if auth:
            self.headers["Authorization"] = "Basic " + base64.b64encode(auth.encode()).decode()
        self.context = ssl._create_unverified_context() if insecure else None  # noqa: S323

    def open(self, request: urllib.request.Request, timeout: int = 60):
        return urllib.request.urlopen(request, timeout=timeout, context=self.context)  # noqa: S310

    def call(self, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            self.api + path,
            data=data,
            headers=self.headers,
            method="POST" if data else "GET",
        )
        with self.open(request) as response:
            return json.loads(response.read())

    def dashboard_status(self) -> int:
        request = urllib.request.Request(self.dashboard, headers=self.headers)
        with self.open(request, timeout=30) as response:
            return response.status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect-existing-audit", action="store_true")
    parser.add_argument("--base-url", help="production origin; API at /api, dashboard at /")
    parser.add_argument("--user")
    parser.add_argument("--password")
    parser.add_argument("--insecure", action="store_true", help="accept a self-signed certificate")
    args = parser.parse_args()

    if args.base_url:
        api, dashboard = args.base_url.rstrip("/") + "/api", args.base_url
    else:
        api, dashboard = "http://localhost:8000", "http://localhost:8501"
    auth = f"{args.user}:{args.password}" if args.user else None
    client = Client(api, dashboard, auth, args.insecure)

    for _ in range(60):
        try:
            if client.call("/ready")["status"] == "ready":
                break
        except Exception:  # noqa: BLE001 - retry while containers settle
            pass
        time.sleep(2)
    else:
        raise SystemExit("API did not become ready")

    before = client.call("/audit")["summary"]["predictions"]
    if args.expect_existing_audit and before < 1:
        raise AssertionError("Postgres audit rows did not survive API restart")
    applicant = json.loads(
        Path("data/demo/synthetic_applicants.json").read_text(encoding="utf-8")
    )["applicants"][0]["features"]
    prediction = client.call("/predict", {"applicant": applicant, "explain": True})
    client.call("/counterfactual", {"applicant": applicant, "steps": 5})
    client.call(
        "/review",
        {
            "prediction_id": prediction["prediction_id"],
            "reviewer": "docker-smoke",
            "new_decision": prediction["simulated_decision"],
            "reason": "Automated simulation-only Docker smoke review",
        },
    )
    after = client.call("/audit")["summary"]
    assert after["predictions"] > before and after["reviews"] >= 1
    assert client.call("/registry")["champion"]
    for _ in range(30):  # the dashboard starts after the API reports healthy
        try:
            assert client.dashboard_status() == 200
            break
        except OSError:
            time.sleep(2)
    else:
        raise SystemExit(f"dashboard did not answer at {dashboard}")
    print("smoke test passed")


if __name__ == "__main__":
    main()
