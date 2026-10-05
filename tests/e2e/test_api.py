"""End-to-end API tests: raw applicant -> validation -> model -> policy -> response.

The central assertion of this file is that **an invalid request never becomes a
score**. A malformed applicant that returns HTTP 200 with a plausible-looking
probability is the worst failure a credit-scoring service can have, so the
rejection cases outnumber the happy path here on purpose.
"""

from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("fastapi")
from credit_risk.config.paths import PATHS  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    if not (PATHS.reports / "calibration" / "calibration.json").exists():
        pytest.skip("run `make pipeline` first")
    database_path = tmp_path_factory.mktemp("api-db") / "platform.db"
    previous_url = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = f"sqlite:///{database_path.as_posix()}"

    from database.repository import init_database, register_model, register_policy, session_scope

    calibration = json.loads(
        (PATHS.reports / "calibration" / "calibration.json").read_text(encoding="utf-8")
    )
    policy = json.loads(
        (PATHS.artifacts / "policy" / "policy-v1.json").read_text(encoding="utf-8")
    )
    init_database(drop=True)
    with session_scope() as session:
        model = register_model(
            session,
            name=calibration["model"],
            version=calibration["artifact"]["sha256"][:12],
            stage="champion",
            artifact_path=calibration["artifact"]["path"],
            artifact_sha256=calibration["artifact"]["sha256"],
            calibration_method=calibration["selection"]["method"],
            feature_schema_version="gold-v1",
        )
        model.stage = "champion"
        register_policy(
            session,
            version=policy["version"],
            review_threshold=policy["review_threshold"],
            decline_threshold=policy["decline_threshold"],
            bands=policy["bands"],
            cost_matrix=policy["metadata"]["cost_matrix"],
            active=True,
        )
    from api.main import app

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        if previous_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = previous_url


@pytest.fixture(scope="module")
def applicant() -> dict:
    """A versioned synthetic applicant; the portable test path needs no gold table."""
    path = PATHS.root / "data" / "demo" / "synthetic_applicants.json"
    if not path.exists():
        pytest.skip("run `python scripts/export_demo_applicants.py` first")
    return json.loads(path.read_text(encoding="utf-8"))["applicants"][0]["features"]


class TestOps:
    def test_health_is_liveness_only(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_ready_reports_artefact_state(self, client):
        payload = client.get("/ready").json()
        assert payload["status"] == "ready"
        assert payload["model_loaded"] and payload["policy_loaded"]

    def test_model_endpoint_states_the_target_meaning(self, client):
        payload = client.get("/model").json()
        assert "NOT a Basel default" in payload["target_definition"]
        assert payload["review_threshold"] < payload["decline_threshold"]
        assert "not be used for real credit decisions" in payload["disclaimer"]

    def test_model_metrics_come_from_the_benchmark(self, client):
        payload = client.get("/model/metrics").json()
        assert 0.7 < payload["test"]["roc_auc"] < 0.9
        assert "selection_rule" in payload


class TestPredict:
    def test_scores_a_valid_applicant(self, client, applicant):
        response = client.post("/predict", json={"applicant": applicant})
        assert response.status_code == 200
        payload = response.json()
        assert 0.0 <= payload["risk_probability"] <= 1.0
        assert payload["risk_band"] in {"LOW", "MEDIUM", "HIGH", "VERY_HIGH"}
        assert payload["simulated_decision"] in {"ACCEPT", "MANUAL_REVIEW", "DECLINE"}

    def test_response_always_carries_its_versions(self, client, applicant):
        payload = client.post("/predict", json={"applicant": applicant}).json()
        for field in (
            "model_name",
            "model_version",
            "calibration_method",
            "policy_version",
            "feature_schema_version",
            "prediction_id",
            "scored_at",
        ):
            assert payload[field], field

    def test_every_response_is_labelled_simulated(self, client, applicant):
        payload = client.post("/predict", json={"applicant": applicant}).json()
        assert "SIMULATED" in payload["disclaimer"]

    def test_prediction_ids_are_unique(self, client, applicant):
        first = client.post("/predict", json={"applicant": applicant}).json()
        second = client.post("/predict", json={"applicant": applicant}).json()
        assert first["prediction_id"] != second["prediction_id"]
        assert first["risk_probability"] == second["risk_probability"]

    def test_scoring_is_deterministic(self, client, applicant):
        scores = {
            client.post("/predict", json={"applicant": applicant}).json()[
                "risk_probability"
            ]
            for _ in range(3)
        }
        assert len(scores) == 1


class TestRejection:
    """An invalid request must never come back as a score."""

    def test_empty_payload_is_rejected(self, client):
        assert client.post("/predict", json={}).status_code == 422

    def test_negative_income_is_rejected(self, client, applicant):
        bad = {**applicant, "AMT_INCOME_TOTAL": -1000}
        response = client.post("/predict", json={"applicant": bad})
        assert response.status_code == 422

    def test_positive_days_birth_is_rejected(self, client, applicant):
        """A positive offset would mean the applicant is not yet born."""
        bad = {**applicant, "DAYS_BIRTH": 500}
        assert client.post("/predict", json={"applicant": bad}).status_code == 422

    def test_out_of_range_external_score_is_rejected(self, client, applicant):
        bad = {**applicant, "EXT_SOURCE_2": 7.5}
        assert client.post("/predict", json={"applicant": bad}).status_code == 422

    def test_wrong_type_is_rejected(self, client, applicant):
        bad = {**applicant, "AMT_CREDIT": "a lot of money"}
        assert client.post("/predict", json={"applicant": bad}).status_code == 422

    def test_missing_required_features_do_not_silently_score(self, client):
        response = client.post("/predict", json={"applicant": {"SK_ID_CURR": 1}})
        assert response.status_code in {422, 500}
        assert "risk_probability" not in response.json()

    def test_negative_children_is_rejected(self, client, applicant):
        bad = {**applicant, "CNT_CHILDREN": -2}
        assert client.post("/predict", json={"applicant": bad}).status_code == 422


class TestBatch:
    def test_scores_several_applicants(self, client, applicant):
        response = client.post("/predict/batch", json={"applicants": [applicant] * 3})
        assert response.status_code == 200
        payload = response.json()
        assert payload["count"] == 3
        assert len({p["prediction_id"] for p in payload["predictions"]}) == 3

    def test_empty_batch_is_rejected(self, client):
        assert client.post("/predict/batch", json={"applicants": []}).status_code == 422

    def test_oversized_batch_is_rejected(self, client, applicant):
        response = client.post("/predict/batch", json={"applicants": [applicant] * 1001})
        assert response.status_code == 422


class TestExplain:
    def test_returns_deterministic_reason_codes(self, client, applicant):
        response = client.post("/explain", json={"applicant": applicant})
        if response.status_code == 503:
            pytest.skip("explainer unavailable in this environment")
        payload = response.json()
        explanation = payload["explanation"]
        assert explanation["risk_increasing"]
        assert all(
            entry["direction"] == "increases_risk"
            for entry in explanation["risk_increasing"]
        )
        assert all(
            entry["direction"] == "reduces_risk"
            for entry in explanation["risk_reducing"]
        )

    def test_same_applicant_gives_the_same_reasons(self, client, applicant):
        first = client.post("/explain", json={"applicant": applicant})
        if first.status_code == 503:
            pytest.skip("explainer unavailable in this environment")
        second = client.post("/explain", json={"applicant": applicant})
        assert [e["reason"] for e in first.json()["explanation"]["risk_increasing"]] == [
            e["reason"] for e in second.json()["explanation"]["risk_increasing"]
        ]

    def test_protected_attributes_never_appear_as_reasons(self, client, applicant):
        response = client.post("/explain", json={"applicant": applicant})
        if response.status_code == 503:
            pytest.skip("explainer unavailable in this environment")
        explanation = response.json()["explanation"]
        features = {
            entry["feature"]
            for entry in explanation["risk_increasing"] + explanation["risk_reducing"]
        }
        assert not features & {"CODE_GENDER", "AGE_YEARS", "DAYS_BIRTH"}


class TestPolicySimulation:
    def test_a_stricter_policy_can_change_the_decision(self, client):
        response = client.post(
            "/policy/simulate",
            json={
                "risk_probability": 0.09,
                "review_threshold": 0.02,
                "decline_threshold": 0.05,
            },
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["proposed_policy"]["simulated_decision"] == "DECLINE"
        assert payload["decision_changed"] is True

    def test_decline_below_review_is_rejected(self, client):
        response = client.post(
            "/policy/simulate",
            json={
                "risk_probability": 0.1,
                "review_threshold": 0.3,
                "decline_threshold": 0.1,
            },
        )
        assert response.status_code == 422

    def test_out_of_range_risk_is_rejected(self, client):
        response = client.post(
            "/policy/simulate",
            json={
                "risk_probability": 1.5,
                "review_threshold": 0.1,
                "decline_threshold": 0.2,
            },
        )
        assert response.status_code == 422


class TestErrorHygiene:
    def test_no_stack_trace_reaches_the_caller(self, client):
        response = client.post("/predict", json={"applicant": {"SK_ID_CURR": 1}})
        body = response.text.lower()
        assert "traceback" not in body
        assert "file \"" not in body

    def test_unknown_route_is_404(self, client):
        assert client.get("/does-not-exist").status_code == 404


class TestReadinessStatusCode:
    def test_not_ready_is_503(self, client, monkeypatch):
        from api import main

        monkeypatch.setitem(main.STATE, "service", None)
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["status"] == "not_ready"
