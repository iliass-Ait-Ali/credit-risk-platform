"""Artefact loading and the scoring service itself.

Kept separate from ``main.py`` so the routing layer contains no ML logic: the
API's job is validation, versioning and transport, nothing else.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from credit_risk.config.paths import PATHS
from credit_risk.decisioning.policy import DecisionPolicy, RiskBand, build_policy
from credit_risk.explainability.counterfactual import explore
from credit_risk.utils.hashing import file_digest
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

DISCLAIMER = (
    "SIMULATED DECISION. This service scores a payment-difficulty model trained "
    "on a public dataset; it is not connected to any lender and its output must "
    "not be used for real credit decisions."
)
TARGET_DEFINITION = (
    "TARGET = late payment beyond X days on at least one of the first Y "
    "instalments (Home Credit definition). This is an early payment-difficulty "
    "flag, NOT a Basel default."
)
FEATURE_SCHEMA_VERSION = "gold-v1"
FEATURE_POLICY_VERSION = "feature-policy-v1"


@dataclass
class ScoringService:
    """Loaded artefacts plus the scoring path, with versions attached."""

    model: Any
    policy: DecisionPolicy
    model_name: str
    model_version: str
    calibration_method: str
    n_features: int
    explainer: Any | None = None
    model_version_id: str | None = None
    policy_version_id: str | None = None

    @property
    def persistence_enabled(self) -> bool:
        """Audit rows need registry foreign keys; without them we do not fake one."""
        return bool(self.model_version_id and self.policy_version_id)

    def persist(self, payload: dict[str, Any], row: dict[str, Any]) -> None:
        """Write one prediction to the audit trail. Never fails the request.

        A scoring service that returns 500 because its audit database is down is
        worse than one that scores and logs the gap - but the gap is logged at
        ERROR, never swallowed.
        """
        if not self.persistence_enabled:
            return
        try:
            from database.repository import payload_digest, record_prediction, session_scope

            with session_scope() as session:
                record_prediction(
                    session,
                    prediction_id=payload["prediction_id"],
                    applicant_id=row.get("SK_ID_CURR"),
                    risk_probability=payload["risk_probability"],
                    risk_band=payload["risk_band"],
                    simulated_decision=payload["simulated_decision"],
                    model_version_id=str(self.model_version_id),
                    policy_version_id=str(self.policy_version_id),
                    feature_schema_version=payload["feature_schema_version"],
                    payload_sha256=payload_digest(row),
                    source="api",
                    explanation=payload.get("explanation"),
                )
        except Exception as error:  # noqa: BLE001 - never fail a score on audit I/O
            logger.error("audit write failed for %s: %s", payload["prediction_id"], error)

    def _score_frame(self, rows: list[dict[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame(rows)

    def counterfactuals(self, row: dict[str, Any], steps: int = 9) -> dict[str, Any]:
        """Phase 13 - sweep the actionable features and report decision flips."""
        frame = self._score_frame([row])
        return explore(self.model, frame.iloc[0], self.policy, steps=steps).to_dict()

    def predict(self, rows: list[dict[str, Any]], explain: bool = False) -> list[dict[str, Any]]:
        """Score applicants and apply the policy. Raises on contract breach."""
        frame = self._score_frame(rows)
        risks = self.model.predict_risk(frame)
        decisions = self.policy.decide_batch(risks)
        now = datetime.now(UTC).isoformat(timespec="seconds")

        results: list[dict[str, Any]] = []
        for position, risk in enumerate(risks):
            payload: dict[str, Any] = {
                "prediction_id": str(uuid.uuid4()),
                "risk_probability": float(risk),
                "risk_band": str(decisions.iloc[position]["risk_band"]),
                "simulated_decision": str(decisions.iloc[position]["simulated_decision"]),
                "model_name": self.model_name,
                "model_version": self.model_version,
                "calibration_method": self.calibration_method,
                "policy_version": self.policy.version,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "scored_at": now,
                "disclaimer": DISCLAIMER,
                "explanation": None,
            }
            if explain and self.explainer is not None:
                local = self.explainer.explain_row(frame, position)
                payload["explanation"] = {
                    "risk_increasing": local["risk_increasing"],
                    "risk_reducing": local["risk_reducing"],
                }
            self.persist(payload, rows[position])
            results.append(payload)
        return results

    def simulate_policy(
        self, risk: float, review_threshold: float, decline_threshold: float
    ) -> dict[str, Any]:
        """Apply an alternative policy to an existing risk, without rescoring."""
        alternative = build_policy(
            review_threshold=review_threshold,
            decline_threshold=decline_threshold,
            version="ad-hoc-simulation",
            notes="constructed per request; not a registered policy version",
        )
        current = self.policy.decide(risk)
        proposed = alternative.decide(risk)
        return {
            "risk_probability": risk,
            "current_policy": {
                "version": self.policy.version,
                "risk_band": current["risk_band"],
                "simulated_decision": current["simulated_decision"],
            },
            "proposed_policy": {
                "review_threshold": review_threshold,
                "decline_threshold": decline_threshold,
                "risk_band": proposed["risk_band"],
                "simulated_decision": proposed["simulated_decision"],
            },
            "decision_changed": current["simulated_decision"]
            != proposed["simulated_decision"],
            "disclaimer": DISCLAIMER,
        }

    def info(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "calibration_method": self.calibration_method,
            "n_features": self.n_features,
            "trained_on": "Home Credit application_train, 70/15/15 stratified split",
            "target_definition": TARGET_DEFINITION,
            "policy_version": self.policy.version,
            "review_threshold": self.policy.review_threshold,
            "decline_threshold": self.policy.decline_threshold,
            "evaluation_protocol": (
                "70/15/15 stratified development split; the test partition is a "
                "reporting holdout previously exposed during development"
            ),
            "feature_policy_version": FEATURE_POLICY_VERSION,
            "scope": "SIMULATION ONLY",
            "disclaimer": DISCLAIMER,
        }


def _policy_from_artifact(path: Path) -> DecisionPolicy:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return DecisionPolicy(
        version=payload["version"],
        review_threshold=float(payload["review_threshold"]),
        decline_threshold=float(payload["decline_threshold"]),
        bands=tuple(
            RiskBand(
                name=band["band"],
                upper=float(band["upper_exclusive"]),
                action=band["action"],
                description=band["description"],
            )
            for band in payload["bands"]
        ),
        notes=payload.get("notes", ""),
        metadata=payload.get("metadata", {}),
    )


def load_service(with_explainer: bool = True) -> ScoringService:
    """Load the calibrated champion and the frozen policy from disk.

    Raises ``FileNotFoundError`` with the command that produces the missing
    artefact, so a fresh clone gets an actionable message rather than a stack
    trace about a pickle.
    """
    calibration_path = PATHS.reports / "calibration" / "calibration.json"
    if not calibration_path.exists():
        raise FileNotFoundError(
            "calibration record missing - run `python scripts/calibrate_model.py`"
        )
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    manifest_path = PATHS.artifacts / "runtime_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("runtime manifest missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_path = PATHS.root / str(calibration["artifact"]["path"]).replace("\\", "/")
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} missing - run `make pipeline`")
    model_hash = file_digest(model_path)
    if (
        model_hash != manifest["model"]["sha256"]
        or model_hash != calibration["artifact"]["sha256"]
    ):
        raise RuntimeError("model hash mismatch; refusing to start")
    model = joblib.load(model_path)

    policy_dir = PATHS.artifacts / "policy"
    policies = sorted(policy_dir.glob("*.json")) if policy_dir.exists() else []
    if not policies:
        raise FileNotFoundError(
            "no policy artefact - run `python scripts/threshold_lab.py`"
        )
    policy = _policy_from_artifact(policies[-1])
    if file_digest(policies[-1]) != manifest["policy"]["sha256"]:
        raise RuntimeError("policy hash mismatch; refusing to start")

    aligner = model.pipeline.named_steps["align"]
    n_features = len(aligner.columns_)

    explainer = None
    if with_explainer:
        try:
            from credit_risk.explainability.shap_explainer import build_explainer
            demo_path = PATHS.root / manifest["explainer_background"]
            demo = json.loads(demo_path.read_text(encoding="utf-8"))
            background = pd.DataFrame([row["features"] for row in demo["applicants"]])
            explainer = build_explainer(model.pipeline, background)
        except Exception as error:  # noqa: BLE001 - explanations are optional
            logger.warning("explainer unavailable, /explain will 503: %s", error)

    model_version_id, policy_version_id = _registry_ids(policy.version)

    logger.info(
        "loaded %s (%s calibration) with policy %s; audit trail %s",
        calibration["model"],
        calibration["selection"]["method"],
        policy.version,
        "enabled" if model_version_id and policy_version_id else "disabled (not registered)",
    )
    return ScoringService(
        model=model,
        policy=policy,
        model_name=calibration["model"],
        model_version=calibration["artifact"]["sha256"][:12],
        calibration_method=calibration["selection"]["method"],
        n_features=n_features,
        explainer=explainer,
        model_version_id=model_version_id,
        policy_version_id=policy_version_id,
    )


def _registry_ids(policy_version: str) -> tuple[str | None, str | None]:
    """Look up the registered champion and policy so predictions can be linked.

    Returns ``(None, None)`` when the registry has not been populated - the
    service still scores, it simply does not pretend to have an audit trail.
    """
    try:
        from database.models import PolicyVersion
        from database.repository import active_champion, session_scope
        from sqlalchemy import select

        with session_scope() as session:
            champion = active_champion(session)
            policy_row = session.scalar(
                select(PolicyVersion).where(PolicyVersion.version == policy_version)
            )
            return (
                champion.id if champion else None,
                policy_row.id if policy_row else None,
            )
    except Exception as error:  # noqa: BLE001 - the API must start without a database
        logger.warning("registry unavailable, audit trail disabled: %s", error)
        return None, None


def model_card_text() -> str:
    path = PATHS.root / "model_cards" / "MODEL_CARD.md"
    if not path.exists():
        raise FileNotFoundError("model card not generated - run `make governance`")
    return path.read_text(encoding="utf-8")


def artifact_digest(path: Path) -> str:
    return file_digest(path)
