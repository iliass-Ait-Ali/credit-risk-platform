"""Phase 18 - the operational database schema.

This database stores **platform lifecycle**, not the Kaggle dataset. Duplicating
307,511 training rows into Postgres would add nothing; what has no other home is
the record of what the platform *did*: which model version scored which
applicant, under which policy, with what explanation, and who overrode it.

Two rules shape the schema:

1. **Every prediction is reconstructible.** A row in ``prediction_events`` names
   the model version, the policy version and the feature-schema version that
   produced it, so a decision can be re-derived years later.
2. **No unnecessary applicant data.** The platform stores the applicant's
   identifier and a hash of the scored payload - not the payload. Keeping a full
   copy of every applicant's financial history in an audit table because it is
   convenient is exactly the habit that turns a demo into a breach.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for the operational schema."""


class ModelVersion(Base):
    """A registered model artefact and its lifecycle stage."""

    __tablename__ = "model_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    stage: Mapped[str] = mapped_column(String(20), nullable=False, default="candidate")
    artifact_path: Mapped[str] = mapped_column(String(500), nullable=False)
    artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    calibration_method: Mapped[str | None] = mapped_column(String(40))
    test_roc_auc: Mapped[float | None] = mapped_column(Float)
    test_brier: Mapped[float | None] = mapped_column(Float)
    calibration_bias: Mapped[float | None] = mapped_column(Float)
    feature_schema_version: Mapped[str] = mapped_column(String(40), nullable=False)
    training_rows: Mapped[int | None] = mapped_column(Integer)
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    predictions: Mapped[list[PredictionEvent]] = relationship(back_populates="model")

    __table_args__ = (
        UniqueConstraint("name", "version", name="uq_model_name_version"),
        Index("ix_model_stage", "stage"),
    )


class PolicyVersion(Base):
    """A versioned decision policy. Thresholds change without retraining."""

    __tablename__ = "policy_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    version: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    review_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    decline_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    bands: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    cost_matrix: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    predictions: Mapped[list[PredictionEvent]] = relationship(back_populates="policy")


class PredictionEvent(Base):
    """One scoring event.

    ``payload_sha256`` is a digest of the scored features, not the features
    themselves: it proves *what* was scored without retaining an applicant's
    financial record in an audit table.
    """

    __tablename__ = "prediction_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    applicant_id: Mapped[int | None] = mapped_column(Integer)
    risk_probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_band: Mapped[str] = mapped_column(String(20), nullable=False)
    simulated_decision: Mapped[str] = mapped_column(String(20), nullable=False)
    model_version_id: Mapped[str] = mapped_column(
        ForeignKey("model_versions.id"), nullable=False
    )
    policy_version_id: Mapped[str] = mapped_column(
        ForeignKey("policy_versions.id"), nullable=False
    )
    feature_schema_version: Mapped[str] = mapped_column(String(40), nullable=False)
    payload_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(40), default="api")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    model: Mapped[ModelVersion] = relationship(back_populates="predictions")
    policy: Mapped[PolicyVersion] = relationship(back_populates="predictions")
    explanation: Mapped[ExplanationEvent | None] = relationship(
        back_populates="prediction", uselist=False
    )
    review: Mapped[HumanReview | None] = relationship(
        back_populates="prediction", uselist=False
    )

    __table_args__ = (
        Index("ix_prediction_created", "created_at"),
        Index("ix_prediction_applicant", "applicant_id"),
        Index("ix_prediction_decision", "simulated_decision"),
    )


class ExplanationEvent(Base):
    """The reason codes served with a prediction, stored for auditability."""

    __tablename__ = "explanation_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    prediction_id: Mapped[str] = mapped_column(
        ForeignKey("prediction_events.id"), nullable=False, unique=True
    )
    method: Mapped[str] = mapped_column(String(60), nullable=False)
    risk_increasing: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    risk_reducing: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    prediction: Mapped[PredictionEvent] = relationship(back_populates="explanation")


class HumanReview(Base):
    """Phase 19 - an analyst's confirmation or override.

    ``reason`` is NOT NULL by design: an override without a recorded reason is
    an unexplained decision, which is precisely what an audit trail exists to
    prevent.
    """

    __tablename__ = "human_reviews"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    prediction_id: Mapped[str] = mapped_column(
        ForeignKey("prediction_events.id"), nullable=False, unique=True
    )
    reviewer: Mapped[str] = mapped_column(String(120), nullable=False)
    previous_decision: Mapped[str] = mapped_column(String(20), nullable=False)
    new_decision: Mapped[str] = mapped_column(String(20), nullable=False)
    is_override: Mapped[bool] = mapped_column(Boolean, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    prediction: Mapped[PredictionEvent] = relationship(back_populates="review")

    __table_args__ = (Index("ix_review_reviewer", "reviewer"),)


class ValidationRun(Base):
    """A recorded run of the independent validation layer."""

    __tablename__ = "validation_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    global_status: Mapped[str] = mapped_column(String(80), nullable=False)
    dimensions: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    blocking_dimensions: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    model_version_id: Mapped[str | None] = mapped_column(ForeignKey("model_versions.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class MonitoringSnapshot(Base):
    """One monitoring run. ``simulated`` is stored, never inferred."""

    __tablename__ = "monitoring_snapshots"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    reference: Mapped[str] = mapped_column(String(60), nullable=False)
    current: Mapped[str] = mapped_column(String(60), nullable=False)
    max_feature_psi: Mapped[float | None] = mapped_column(Float)
    score_psi: Mapped[float | None] = mapped_column(Float)
    schema_intact: Mapped[bool] = mapped_column(Boolean, default=True)
    simulated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    detail: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class SystemEvent(Base):
    """Anything else worth an audit line: startup, artefact load, config change."""

    __tablename__ = "system_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    kind: Mapped[str] = mapped_column(String(60), nullable=False)
    severity: Mapped[str] = mapped_column(String(20), nullable=False, default="info")
    message: Mapped[str] = mapped_column(Text, nullable=False)
    detail: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    __table_args__ = (Index("ix_system_kind", "kind"),)


#: Stages a registered model can occupy.
STAGES: tuple[str, ...] = ("candidate", "challenger", "champion", "retired")
