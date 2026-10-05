"""Exercise the supported portable flow against the running Compose stack."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

API = "http://localhost:8000"


def call(path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        API + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        return json.loads(response.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect-existing-audit", action="store_true")
    args = parser.parse_args()
    for _ in range(60):
        try:
            ready = call("/ready")
            if ready["status"] == "ready":
                break
        except Exception:  # noqa: BLE001 - retry while containers settle
            pass
        time.sleep(2)
    else:
        raise SystemExit("API did not become ready")

    before = call("/audit")["summary"]["predictions"]
    if args.expect_existing_audit and before < 1:
        raise AssertionError("Postgres audit rows did not survive API restart")
    applicant = json.loads(
        Path("data/demo/synthetic_applicants.json").read_text(encoding="utf-8")
    )["applicants"][0]["features"]
    prediction = call("/predict", {"applicant": applicant, "explain": True})
    call("/counterfactual", {"applicant": applicant, "steps": 5})
    call(
        "/review",
        {
            "prediction_id": prediction["prediction_id"],
            "reviewer": "docker-smoke",
            "new_decision": prediction["simulated_decision"],
            "reason": "Automated simulation-only Docker smoke review",
        },
    )
    after = call("/audit")["summary"]
    assert after["predictions"] > before and after["reviews"] >= 1
    assert call("/registry")["champion"]
    for _ in range(30):  # the dashboard starts after the API reports healthy
        try:
            with urllib.request.urlopen("http://localhost:8501", timeout=30) as response:  # noqa: S310
                assert response.status == 200
            break
        except OSError:
            time.sleep(2)
    else:
        raise SystemExit("dashboard did not answer on :8501")


if __name__ == "__main__":
    main()
