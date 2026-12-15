"""Session management and the write paths for the audit trail.

SQLite by default so the platform runs from a clone with no services; Postgres
via ``DATABASE_URL`` when the compose stack is up. The schema is identical - the
only Postgres-specific feature avoided is a native JSONB column, and SQLAlchemy's
``JSON`` type maps to JSONB there anyway.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from credit_risk.config.paths import PATHS
from credit_risk.utils.logging import get_logger
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from database import portal_models  # noqa: F401  (registers the portal tables on Base)
from database.models import (
    Base,
    ExplanationEvent,
    HumanReview,
    ModelVersion,
    MonitoringSnapshot,
    PolicyVersion,
    PredictionEvent,
    SystemEvent,
    ValidationRun,
)

logger = get_logger(__name__)

_ENGINE: Engine | None = None
_ENGINE_TARGET: str | None = None
_SESSION_FACTORY: sessionmaker[Session] | None = None


def database_url() -> str:
    """``$DATABASE_URL`` if set, else a SQLite file under ``artifacts/``."""
    configured = os.environ.get("DATABASE_URL")
    if configured:
        return configured
    PATHS.ensure(PATHS.artifacts)
    path = str(PATHS.artifacts / "platform.db").replace("\\", "/")
    return f"sqlite:///{path}"


def _finite_or_none(value: Any) -> Any:
    """Replace non-finite floats with ``None``, recursively.

    Python's ``json`` happily writes ``Infinity``/``NaN``; Postgres JSON rejects
    them (SQLite does not). The policy's open-ended top band is the live case.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_or_none(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_finite_or_none(item) for item in value]
    return value


def _json_serializer(value: Any) -> str:
    return json.dumps(_finite_or_none(value), allow_nan=False)


def get_engine(url: str | None = None, echo: bool = False) -> Engine:
    global _ENGINE, _ENGINE_TARGET, _SESSION_FACTORY
    target = url or database_url()
    # Compare the requested URL, not ``str(engine.url)``, which masks the password.
    if _ENGINE is None or target != _ENGINE_TARGET:
        _ENGINE = create_engine(target, echo=echo, future=True, json_serializer=_json_serializer)
        _ENGINE_TARGET = target
        _SESSION_FACTORY = sessionmaker(bind=_ENGINE, expire_on_commit=False)
        logger.info("database engine: %s", _ENGINE.url.render_as_string(hide_password=True))
    return _ENGINE


def init_database(url: str | None = None, drop: bool = False) -> Engine:
    """Create the schema. ``drop=True`` is destructive and never the default."""
    engine = get_engine(url)
    if drop:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    return engine


@contextmanager
def session_scope(url: str | None = None) -> Iterator[Session]:
    """Transactional scope: commit on success, roll back on any exception."""
    get_engine(url)
    assert _SESSION_FACTORY is not None
    session = _SESSION_FACTORY()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def payload_digest(payload: dict[str, Any]) -> str:
    """Stable digest of a scored payload.

    The payload itself is never stored: this proves *what* was scored without
    retaining an applicant's financial record in an audit table.
    """
    canonical = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


# --------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------


def register_model(session: Session, **fields: Any) -> ModelVersion:
    """Upsert a model version by (name, version); promotion is a separate act."""
    existing = session.scalar(
        select(ModelVersion).where(
            ModelVersion.name == fields["name"], ModelVersion.version == fields["version"]
        )
    )
    if existing:
        for key, value in fields.items():
            setattr(existing, key, value)
        return existing
    record = ModelVersion(**fields)
    session.add(record)
    session.flush()
    return record


def promote_model(session: Session, model_id: str, stage: str) -> ModelVersion:
    """Move a model to a lifecycle stage, retiring any incumbent champion.

    Exactly one champion at a time is an invariant, not a convention: two
    champions means the serving path is ambiguous.
    """
    from database.models import STAGES

    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    record = session.get(ModelVersion, model_id)
    if record is None:
        raise LookupError(f"model version {model_id} not found")
    if stage == "champion":
        for other in session.scalars(
            select(ModelVersion).where(
                ModelVersion.stage == "champion", ModelVersion.id != model_id
            )
        ):
            other.stage = "retired"
            logger.info("retired previous champion %s %s", other.name, other.version)
    record.stage = stage
    return record


def register_policy(session: Session, **fields: Any) -> PolicyVersion:
    existing = session.scalar(
        select(PolicyVersion).where(PolicyVersion.version == fields["version"])
    )
    if existing:
        for key, value in fields.items():
            setattr(existing, key, value)
        return existing
    record = PolicyVersion(**fields)
    session.add(record)
    session.flush()
    return record


# --------------------------------------------------------------------------
# Audit trail
# --------------------------------------------------------------------------


def record_prediction(
    session: Session,
    *,
    prediction_id: str,
    applicant_id: int | None,
    risk_probability: float,
    risk_band: str,
    simulated_decision: str,
    model_version_id: str,
    policy_version_id: str,
    feature_schema_version: str,
    payload_sha256: str,
    latency_ms: float | None = None,
    source: str = "api",
    explanation: dict[str, Any] | None = None,
) -> PredictionEvent:
    """Persist one scoring event, and its explanation when one was served."""
    event = PredictionEvent(
        id=prediction_id,
        applicant_id=applicant_id,
        risk_probability=risk_probability,
        risk_band=risk_band,
        simulated_decision=simulated_decision,
        model_version_id=model_version_id,
        policy_version_id=policy_version_id,
        feature_schema_version=feature_schema_version,
        payload_sha256=payload_sha256,
        latency_ms=latency_ms,
        source=source,
    )
    session.add(event)
    if explanation:
        session.add(
            ExplanationEvent(
                prediction_id=prediction_id,
                method=explanation.get("method", "SHAP TreeExplainer"),
                risk_increasing=explanation.get("risk_increasing", []),
                risk_reducing=explanation.get("risk_reducing", []),
            )
        )
    session.flush()
    return event


def record_review(
    session: Session,
    *,
    prediction_id: str,
    reviewer: str,
    new_decision: str,
    reason: str,
) -> HumanReview:
    """Phase 19 - confirm or override a simulated decision.

    A reason is mandatory and enforced here as well as in the schema, so the
    error names the real problem instead of surfacing a NOT NULL violation.
    """
    if not reason or not reason.strip():
        raise ValueError("a review must record a reason")
    prediction = session.get(PredictionEvent, prediction_id)
    if prediction is None:
        raise LookupError(f"prediction {prediction_id} not found")
    if prediction.review is not None:
        raise ValueError(f"prediction {prediction_id} has already been reviewed")

    review = HumanReview(
        prediction_id=prediction_id,
        reviewer=reviewer,
        previous_decision=prediction.simulated_decision,
        new_decision=new_decision,
        is_override=new_decision != prediction.simulated_decision,
        reason=reason.strip(),
    )
    session.add(review)
    session.flush()
    return review


def record_validation_run(session: Session, verdict: dict[str, Any]) -> ValidationRun:
    record = ValidationRun(
        global_status=verdict["global_status"],
        dimensions=verdict["dimensions"],
        blocking_dimensions=verdict["blocking_dimensions"],
    )
    session.add(record)
    session.flush()
    return record


def record_monitoring(session: Session, snapshot: dict[str, Any]) -> MonitoringSnapshot:
    record = MonitoringSnapshot(**snapshot)
    session.add(record)
    session.flush()
    return record


def record_system_event(
    session: Session, kind: str, message: str, severity: str = "info", **detail: Any
) -> SystemEvent:
    record = SystemEvent(
        kind=kind, message=message, severity=severity, detail=detail or None
    )
    session.add(record)
    session.flush()
    return record


# --------------------------------------------------------------------------
# Reads
# --------------------------------------------------------------------------


def active_champion(session: Session) -> ModelVersion | None:
    return session.scalar(select(ModelVersion).where(ModelVersion.stage == "champion"))


def active_policy(session: Session) -> PolicyVersion | None:
    return session.scalar(
        select(PolicyVersion).where(PolicyVersion.active.is_(True)).order_by(
            PolicyVersion.created_at.desc()
        )
    )


def audit_trail(session: Session, limit: int = 50) -> list[dict[str, Any]]:
    """Recent prediction events with their decisions, reviews and versions."""
    events = session.scalars(
        select(PredictionEvent).order_by(PredictionEvent.created_at.desc()).limit(limit)
    ).all()
    return [
        {
            "prediction_id": event.id,
            "applicant_id": event.applicant_id,
            "risk_probability": event.risk_probability,
            "risk_band": event.risk_band,
            "simulated_decision": event.simulated_decision,
            "model": f"{event.model.name}:{event.model.version}" if event.model else None,
            "policy": event.policy.version if event.policy else None,
            "explained": event.explanation is not None,
            "reviewed_by": event.review.reviewer if event.review else None,
            "final_decision": (
                event.review.new_decision if event.review else event.simulated_decision
            ),
            "overridden": bool(event.review and event.review.is_override),
            "created_at": event.created_at.isoformat() if event.created_at else None,
        }
        for event in events
    ]


def summary(session: Session) -> dict[str, Any]:
    """Counts for the dashboard and the API monitoring endpoint."""
    decisions: dict[str, int] = {
        str(decision): int(count)
        for decision, count in session.execute(
            select(PredictionEvent.simulated_decision, func.count()).group_by(
                PredictionEvent.simulated_decision
            )
        ).all()
    }
    reviews = session.scalar(select(func.count()).select_from(HumanReview)) or 0
    overrides = (
        session.scalar(
            select(func.count()).select_from(HumanReview).where(
                HumanReview.is_override.is_(True)
            )
        )
        or 0
    )
    return {
        "predictions": session.scalar(select(func.count()).select_from(PredictionEvent)) or 0,
        "decisions": decisions,
        "explanations": session.scalar(select(func.count()).select_from(ExplanationEvent))
        or 0,
        "reviews": reviews,
        "overrides": overrides,
        "override_rate": overrides / reviews if reviews else 0.0,
        "model_versions": session.scalar(select(func.count()).select_from(ModelVersion)) or 0,
        "policy_versions": session.scalar(select(func.count()).select_from(PolicyVersion))
        or 0,
        "mean_risk": session.scalar(select(func.avg(PredictionEvent.risk_probability))),
    }
