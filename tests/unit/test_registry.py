"""Experiment tracking (MLflow) and the operational registry snapshot."""

from __future__ import annotations

import pytest
from credit_risk.governance import registry
from database.repository import (
    init_database,
    promote_model,
    register_model,
    register_policy,
    session_scope,
)


@pytest.fixture
def mlflow_store(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    return uri


def test_tracking_uri_honours_the_environment(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.example")
    assert registry.tracking_uri() == "http://tracking.example"


def test_tracking_uri_defaults_to_a_local_sqlite_file(monkeypatch, tmp_path):
    from credit_risk.config.paths import Paths

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(registry, "PATHS", Paths(tmp_path))
    uri = registry.tracking_uri()
    assert uri.startswith("sqlite:///") and uri.endswith("artifacts/mlflow.db")
    assert "\\" not in uri


def test_run_record_round_trips_to_a_dict():
    record = registry.RunRecord("id", "n", {"a": 1}, {"m": 0.5}, {"t": "x"}, ["f.txt"])
    assert record.to_dict()["artifacts"] == ["f.txt"]


def test_log_run_keeps_numeric_metrics_and_drops_nan_and_text(mlflow_store, tmp_path):
    artefact = tmp_path / "note.txt"
    artefact.write_text("evidence", encoding="utf-8")
    record = registry.log_run(
        "unit-test-run",
        params={"depth": 6},
        metrics={"auc": 0.78, "bad": float("nan"), "label": "text"},
        tags={"stage": "test"},
        artifacts=[artefact, tmp_path / "missing.txt"],
    )
    assert record is not None
    assert record.metrics == {"auc": 0.78}
    assert record.artifacts == ["note.txt"]
    assert record.tags["stage"] == "test"


def test_list_runs_returns_logged_runs(mlflow_store):
    assert registry.list_runs() == []
    registry.log_run("first", {}, {"auc": 0.7})
    runs = registry.list_runs()
    assert len(runs) == 1 and runs[0]["metrics.auc"] == 0.7


def test_registry_state_reports_the_single_champion(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'ops.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    init_database(url, drop=True)
    with session_scope(url) as session:
        model = register_model(
            session,
            name="lightgbm",
            version="abc",
            stage="candidate",
            artifact_path="artifacts/models/x.joblib",
            artifact_sha256="0" * 64,
            calibration_method="identity",
            feature_schema_version="gold-v1",
            notes="",
        )
        register_policy(
            session,
            version="p1",
            review_threshold=0.1,
            decline_threshold=0.2,
            bands=[],
            cost_matrix=None,
            active=True,
            notes="",
        )
        promote_model(session, model.id, "champion")

    state = registry.registry_state()
    assert state["champion"]["name"] == "lightgbm"
    assert state["policy"]["version"] == "p1"
    assert [v["stage"] for v in state["versions"]] == ["champion"]


def test_registry_state_is_empty_but_valid_without_a_champion(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'empty.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    init_database(url, drop=True)
    state = registry.registry_state()
    assert state == {"champion": None, "policy": None, "versions": []}
