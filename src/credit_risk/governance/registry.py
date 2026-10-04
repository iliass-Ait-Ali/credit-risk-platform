"""Phase 23 - experiment tracking and the model registry.

Two registries, deliberately, because they answer different questions:

- **MLflow** answers "what did we try?" - every run, its parameters, its metrics
  and its artefacts, including the runs that lost.
- **The operational database** answers "what is serving right now?" - exactly one
  champion, with the policy and feature-schema versions it is paired with.

The serving path reads the second. V0's scorer loaded ``best_model.joblib`` by
filename, which answers neither question and silently changes meaning whenever
someone retrains.

MLflow is an optional dependency: if it is not installed the tracking calls
degrade to a logged warning rather than taking the pipeline down with them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from credit_risk.config.paths import PATHS
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

EXPERIMENT = "credit-risk-platform"
STAGES: tuple[str, ...] = ("candidate", "challenger", "champion", "retired")


def tracking_uri() -> str:
    """Local SQLite backend by default - no server required to use the registry.

    MLflow 3 put the filesystem store into maintenance mode and refuses it
    outright, so a SQLite file is the smallest backend that still works from a
    fresh clone. ``$MLFLOW_TRACKING_URI`` overrides it for a real server.
    """
    configured = os.environ.get("MLFLOW_TRACKING_URI")
    if configured:
        return configured
    PATHS.ensure(PATHS.artifacts)
    path = str(PATHS.artifacts / "mlflow.db").replace("\\", "/")
    return f"sqlite:///{path}"


@dataclass
class RunRecord:
    """What was logged for one training run."""

    run_id: str
    name: str
    params: dict[str, Any]
    metrics: dict[str, float]
    tags: dict[str, str]
    artifacts: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "name": self.name,
            "params": self.params,
            "metrics": self.metrics,
            "tags": self.tags,
            "artifacts": self.artifacts,
        }


def _mlflow() -> Any | None:
    try:
        import mlflow
    except ImportError:  # pragma: no cover - exercised only without the extra
        logger.warning("mlflow not installed; tracking is skipped, not faked")
        return None
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


def log_run(
    name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
    artifacts: list[Path] | None = None,
) -> RunRecord | None:
    """Log one run. Returns ``None`` when MLflow is unavailable.

    Metrics are flattened and coerced to float because MLflow silently drops
    anything it cannot cast, which would leave a run looking complete while
    missing exactly the number someone later wants to compare.
    """
    mlflow = _mlflow()
    if mlflow is None:
        return None

    clean_metrics: dict[str, float] = {}
    for key, value in metrics.items():
        try:
            clean = float(value)
        except (TypeError, ValueError):
            logger.debug("metric %s is not numeric; skipped", key)
            continue
        if clean == clean:  # drop NaN
            clean_metrics[key] = clean

    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics(clean_metrics)
        mlflow.set_tags({**(tags or {}), "platform": "credit-risk-v2"})
        logged: list[str] = []
        for artifact in artifacts or []:
            if artifact.exists() and artifact.stat().st_size < 50 * 1024**2:
                mlflow.log_artifact(str(artifact))
                logged.append(artifact.name)
        return RunRecord(
            run_id=run.info.run_id,
            name=name,
            params=params,
            metrics=clean_metrics,
            tags=dict(tags or {}),
            artifacts=logged,
        )


def list_runs(max_results: int = 100) -> list[dict[str, Any]]:
    """Every tracked run, including the ones that lost."""
    mlflow = _mlflow()
    if mlflow is None:
        return []
    frame = mlflow.search_runs(
        experiment_names=[EXPERIMENT], max_results=max_results
    )
    if frame.empty:
        return []
    columns = [c for c in frame.columns if c.startswith(("metrics.", "tags.")) or c == "run_id"]
    return frame[columns].to_dict(orient="records")


def registry_state() -> dict[str, Any]:
    """Snapshot of the operational registry - the one the scorer reads."""
    from database.models import ModelVersion
    from database.repository import active_champion, active_policy, session_scope
    from sqlalchemy import select

    with session_scope() as session:
        champion = active_champion(session)
        policy = active_policy(session)
        versions = session.scalars(
            select(ModelVersion).order_by(ModelVersion.created_at.desc())
        ).all()
        return {
            "champion": (
                {
                    "name": champion.name,
                    "version": champion.version,
                    "stage": champion.stage,
                    "artifact_path": champion.artifact_path,
                    "test_roc_auc": champion.test_roc_auc,
                    "calibration_method": champion.calibration_method,
                }
                if champion
                else None
            ),
            "policy": (
                {
                    "version": policy.version,
                    "review_threshold": policy.review_threshold,
                    "decline_threshold": policy.decline_threshold,
                }
                if policy
                else None
            ),
            "versions": [
                {
                    "name": v.name,
                    "version": v.version,
                    "stage": v.stage,
                    "test_roc_auc": v.test_roc_auc,
                    "created_at": v.created_at.isoformat() if v.created_at else None,
                }
                for v in versions
            ],
        }
