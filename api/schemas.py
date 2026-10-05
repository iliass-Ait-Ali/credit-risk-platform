"""Pydantic request/response contracts for the scoring API.

The validation here is deliberately strict: an invalid request must be rejected,
never silently coerced into a score. A malformed applicant that returns HTTP 200
with a plausible-looking probability is the single most dangerous failure mode a
credit-scoring service can have.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_BATCH = 1000

RiskBandName = Literal["LOW", "MEDIUM", "HIGH", "VERY_HIGH"]
ActionName = Literal["ACCEPT", "MANUAL_REVIEW", "DECLINE"]


class ApplicantFeatures(BaseModel):
    """One applicant, expressed in gold-table feature space.

    ``extra="allow"`` because the gold schema has 234 columns and pinning every
    one here would duplicate the contract that already lives in
    ``credit_risk.validation.contracts``. The pipeline's ``ColumnAligner`` is the
    real gate: a missing required column raises rather than being imputed.
    The fields named below are validated explicitly because they are the ones an
    integrator is most likely to get wrong.
    """

    model_config = ConfigDict(extra="allow")

    SK_ID_CURR: int | None = Field(default=None, description="applicant identifier")
    AMT_INCOME_TOTAL: float | None = Field(default=None, ge=0)
    AMT_CREDIT: float | None = Field(default=None, ge=0)
    AMT_ANNUITY: float | None = Field(default=None, ge=0)
    AMT_GOODS_PRICE: float | None = Field(default=None, ge=0)
    DAYS_BIRTH: int | None = Field(default=None, le=0)
    CNT_CHILDREN: int | None = Field(default=None, ge=0)
    CODE_GENDER: str | None = None
    NAME_CONTRACT_TYPE: str | None = None
    # Declared explicitly rather than left to `extra="allow"`: a validator on an
    # undeclared field never runs, so an out-of-range external score would have
    # been accepted and scored. The e2e suite caught exactly that.
    EXT_SOURCE_1: float | None = Field(default=None, ge=0.0, le=1.0)
    EXT_SOURCE_2: float | None = Field(default=None, ge=0.0, le=1.0)
    EXT_SOURCE_3: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("DAYS_BIRTH")
    @classmethod
    def birth_must_be_in_the_past(cls, value: int | None) -> int | None:
        """A positive relative offset would mean the applicant is not yet born."""
        if value is not None and value > 0:
            raise ValueError("DAYS_BIRTH is a negative day offset from the application")
        return value

    def to_row(self) -> dict[str, Any]:
        return self.model_dump()


class PredictRequest(BaseModel):
    applicant: ApplicantFeatures
    explain: bool = Field(default=False, description="include SHAP reason codes")


class BatchPredictRequest(BaseModel):
    applicants: list[ApplicantFeatures] = Field(min_length=1, max_length=MAX_BATCH)

    @field_validator("applicants")
    @classmethod
    def batch_within_limit(cls, value: list[ApplicantFeatures]) -> list[ApplicantFeatures]:
        if len(value) > MAX_BATCH:
            raise ValueError(f"batch limited to {MAX_BATCH} applicants")
        return value


class ReasonCodeOut(BaseModel):
    feature: str
    reason: str
    contribution: float
    direction: Literal["increases_risk", "reduces_risk"]
    rank: int


class Explanation(BaseModel):
    risk_increasing: list[ReasonCodeOut]
    risk_reducing: list[ReasonCodeOut]
    method: str = "SHAP TreeExplainer on the raw model output"
    caveat: str = (
        "Attributions, not causal effects. Reason phrases are deterministic "
        "templates selected by the sign of each SHAP contribution; no text is "
        "generated."
    )


class PredictResponse(BaseModel):
    """Every response carries the versions that produced it - always."""

    prediction_id: str
    risk_probability: float = Field(ge=0.0, le=1.0)
    risk_band: RiskBandName
    simulated_decision: ActionName
    model_name: str
    model_version: str
    calibration_method: str
    policy_version: str
    feature_schema_version: str
    scored_at: str
    disclaimer: str
    explanation: Explanation | None = None


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    count: int


class PolicySimulationRequest(BaseModel):
    """Ask what a *different* policy would have decided, without retraining."""

    risk_probability: float = Field(ge=0.0, le=1.0)
    review_threshold: float = Field(gt=0.0, le=1.0)
    decline_threshold: float = Field(gt=0.0, le=1.0)

    @field_validator("decline_threshold")
    @classmethod
    def decline_at_or_above_review(cls, value: float, info: Any) -> float:
        review = info.data.get("review_threshold")
        if review is not None and value < review:
            raise ValueError("decline_threshold must be >= review_threshold")
        return value


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str


class ReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    model_loaded: bool
    policy_loaded: bool
    database_ready: bool
    explainer_loaded: bool
    hashes_verified: bool
    detail: str | None = None


class ModelInfo(BaseModel):
    model_name: str
    model_version: str
    calibration_method: str
    n_features: int
    trained_on: str
    target_definition: str
    policy_version: str
    review_threshold: float
    decline_threshold: float
    evaluation_protocol: str
    feature_policy_version: str
    scope: Literal["SIMULATION ONLY"]
    disclaimer: str


class ReviewRequest(BaseModel):
    """Phase 19 - an analyst confirming or overriding a simulated decision."""

    prediction_id: str = Field(min_length=1)
    reviewer: str = Field(min_length=1, max_length=120)
    new_decision: ActionName
    reason: str = Field(min_length=10, max_length=2000)

    @field_validator("reason")
    @classmethod
    def reason_must_say_something(cls, value: str) -> str:
        """A ten-character minimum is not bureaucracy: an override recorded as
        'ok' is an unexplained decision, which is what the audit trail exists to
        prevent."""
        if len(value.strip()) < 10:
            raise ValueError("a review reason must be at least 10 characters")
        return value.strip()


class ReviewResponse(BaseModel):
    review_id: str
    prediction_id: str
    reviewer: str
    previous_decision: ActionName
    new_decision: ActionName
    is_override: bool
    reason: str
    reviewed_at: str
    disclaimer: str


class CounterfactualRequest(BaseModel):
    """Phase 13 - explore how the model responds to changed inputs."""

    applicant: ApplicantFeatures
    steps: int = Field(default=9, ge=3, le=25)


class CounterfactualResponse(BaseModel):
    baseline_risk: float
    baseline_band: RiskBandName
    baseline_decision: ActionName
    scans: list[dict[str, Any]]
    decision_changes: list[dict[str, Any]]
    disclaimer: str


class AnalystRequest(BaseModel):
    """Phase 27 - ask the analyst about the platform, never about a person."""

    question: str = Field(min_length=3, max_length=1000)
    use_model: bool = Field(
        default=True, description="allow the language model to phrase the retrieved facts"
    )


class AnalystResponse(BaseModel):
    question: str
    answer: str
    mode: Literal["model", "evidence-only", "refused", "unavailable", "empty"]
    topics: list[str]
    sources: list[str]
    facts: list[dict[str, Any]]
    refused: bool


class ErrorResponse(BaseModel):
    error: str
    detail: str
    hint: str | None = None
