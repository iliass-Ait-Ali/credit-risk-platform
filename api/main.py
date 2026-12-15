"""Phase 17 - FastAPI serving layer.

Routing, validation and versioning only: every ML decision was made upstream and
is loaded from a versioned artefact. The dashboard talks to this service; it
never loads a model itself.

    uvicorn api.main:app --reload

Design rules enforced here:

- an invalid payload returns 422 with a reason, never a score;
- every successful response carries the model, calibration and policy versions
  that produced it;
- internal errors return a generic message - stack traces stay in the log.
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

if __package__ in (None, ""):  # pragma: no cover - direct execution convenience
    _root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_root / "src"))
    sys.path.insert(0, str(_root))

from credit_risk import __version__
from credit_risk.utils.logging import get_logger
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse

from api.schemas import (
    ActionName,
    AnalystRequest,
    AnalystResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    CounterfactualRequest,
    CounterfactualResponse,
    HealthResponse,
    ModelInfo,
    PolicySimulationRequest,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
    ReviewRequest,
    ReviewResponse,
)
from api.service import ScoringService, load_service, model_card_text

logger = get_logger(__name__)

STATE: dict[str, Any] = {"service": None, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load artefacts once at startup; a failure degrades /ready, not /health."""
    try:
        STATE["service"] = load_service()
    except Exception as error:  # noqa: BLE001 - reported through /ready
        STATE["error"] = str(error)
        logger.error("startup: artefacts unavailable: %s", error)
    try:
        from api.portal import ensure_schema

        ensure_schema()
    except Exception as error:  # noqa: BLE001 - the portal degrades, scoring keeps working
        logger.error("startup: portal schema unavailable: %s", error)
    yield
    STATE.clear()


app = FastAPI(
    title="Credit Risk Decision Intelligence Platform",
    version=__version__,
    description=(
        "Scores Home Credit applicants for probability of payment difficulty and "
        "applies a simulated decision policy. Not connected to any lender; no "
        "output may be used for real credit decisions."
    ),
    lifespan=lifespan,
)


def require_service() -> ScoringService:
    service = STATE.get("service")
    if service is None:
        raise HTTPException(
            status_code=503,
            detail=STATE.get("error") or "model artefacts not loaded",
        )
    return service


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    """A contract breach from the pipeline is the caller's problem, so 422."""
    logger.warning("rejected request to %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=422,
        content={
            "error": "invalid_request",
            "detail": str(exc),
            "hint": "check the feature schema at GET /model",
        },
    )


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
    """Never leak a stack trace to the caller (Phase 30)."""
    logger.exception("unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "detail": "an internal error occurred"},
    )


@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    """Liveness: the process is up. Says nothing about the model."""
    return HealthResponse(status="ok", service="credit-risk-api", version=__version__)


@app.get("/ready", response_model=ReadyResponse, tags=["ops"])
async def ready(response: Response) -> ReadyResponse:
    """Readiness: artefacts are loaded and the service can actually score.

    Answers 503 when not ready, so ``curl -f`` health checks fail honestly.
    """
    result = _readiness()
    if result.status != "ready":
        response.status_code = 503
    return result


def _readiness() -> ReadyResponse:
    service = STATE.get("service")
    if service is None:
        return ReadyResponse(
            status="not_ready",
            model_loaded=False,
            policy_loaded=False,
            database_ready=False,
            explainer_loaded=False,
            hashes_verified=False,
            detail=STATE.get("error"),
        )
    database_ok = False
    detail = None
    try:
        from database.repository import get_engine
        from sqlalchemy import text

        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
        database_ok = True
    except Exception as error:  # noqa: BLE001 - readiness reports the dependency
        detail = f"database unavailable: {error}"
    return ReadyResponse(
        status="ready" if database_ok and service.explainer is not None else "not_ready",
        model_loaded=True,
        policy_loaded=True,
        database_ready=database_ok,
        explainer_loaded=service.explainer is not None,
        hashes_verified=True,
        detail=detail,
    )


@app.get("/model", response_model=ModelInfo, tags=["model"])
async def model_info() -> ModelInfo:
    """What is loaded, at which version, trained on what, meaning what."""
    return ModelInfo(**require_service().info())


@app.get("/model/metrics", tags=["model"])
async def model_metrics() -> dict[str, Any]:
    """Held-out metrics for the loaded champion, straight from the benchmark."""
    import json

    from credit_risk.config.paths import PATHS

    path = PATHS.reports / "models" / "benchmark.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="benchmark record not generated")
    record = json.loads(path.read_text(encoding="utf-8"))
    champion = record["selection"]["champion"]
    entry = next(m for m in record["models"] if m["name"] == champion)
    return {
        "model": champion,
        "validation": entry["reports"]["validation"],
        "test": entry["reports"]["test"],
        "selection_rule": record["selection"]["rule"],
    }


@app.post("/predict", response_model=PredictResponse, tags=["scoring"])
async def predict(request: PredictRequest) -> PredictResponse:
    """Score one applicant and apply the simulated policy."""
    service = require_service()
    if request.explain and service.explainer is None:
        raise HTTPException(status_code=503, detail="explainer unavailable")
    result = service.predict([request.applicant.to_row()], explain=request.explain)[0]
    return PredictResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["scoring"])
async def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    """Score up to 1,000 applicants in one call."""
    service = require_service()
    rows = [applicant.to_row() for applicant in request.applicants]
    results = service.predict(rows)
    return BatchPredictResponse(
        predictions=[PredictResponse(**row) for row in results], count=len(results)
    )


@app.post("/explain", response_model=PredictResponse, tags=["scoring"])
async def explain(request: PredictRequest) -> PredictResponse:
    """Score with deterministic reason codes attached."""
    service = require_service()
    if service.explainer is None:
        raise HTTPException(status_code=503, detail="explainer unavailable")
    result = service.predict([request.applicant.to_row()], explain=True)[0]
    return PredictResponse(**result)


@app.post("/policy/simulate", tags=["policy"])
async def simulate_policy(request: PolicySimulationRequest) -> dict[str, Any]:
    """Ask what a different policy would decide, without rescoring or retraining."""
    service = require_service()
    return service.simulate_policy(
        request.risk_probability, request.review_threshold, request.decline_threshold
    )


@app.get("/model-card", response_class=PlainTextResponse, tags=["governance"])
async def model_card() -> str:
    """The governance artefact, served alongside the model it describes."""
    try:
        return model_card_text()
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/counterfactual", response_model=CounterfactualResponse, tags=["scoring"])
async def counterfactual(request: CounterfactualRequest) -> CounterfactualResponse:
    """Phase 13 - how does the model respond if an actionable input changes?

    Only features the applicant could plausibly change are varied. There is no
    slider for age or gender: nudging those to watch the score move is a fairness
    probe, not a counterfactual, and offering it in this interface would invite
    exactly the wrong reading.

    Nothing returned here is causal, and nothing returned here is advice.
    """
    service = require_service()
    result = service.counterfactuals(request.applicant.to_row(), steps=request.steps)
    return CounterfactualResponse(**result)


@app.post("/review", response_model=ReviewResponse, tags=["review"])
async def review(request: ReviewRequest) -> ReviewResponse:
    """Phase 19 - an analyst confirms or overrides a simulated decision.

    The reason is mandatory. An override recorded without one is an unexplained
    decision, which is the thing an audit trail exists to prevent.
    """
    try:
        from database.repository import record_review, session_scope
    except ImportError as error:  # pragma: no cover
        raise HTTPException(status_code=503, detail="database unavailable") from error

    try:
        with session_scope() as session:
            record = record_review(
                session,
                prediction_id=request.prediction_id,
                reviewer=request.reviewer,
                new_decision=request.new_decision,
                reason=request.reason,
            )
            payload = ReviewResponse(
                review_id=record.id,
                prediction_id=record.prediction_id,
                reviewer=record.reviewer,
                previous_decision=cast(ActionName, record.previous_decision),
                new_decision=cast(ActionName, record.new_decision),
                is_override=record.is_override,
                reason=record.reason,
                reviewed_at=record.created_at.isoformat() if record.created_at else "",
                disclaimer=(
                    "SIMULATED review of a SIMULATED decision. No real applicant is "
                    "affected by this record."
                ),
            )
        return payload
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/audit", tags=["review"])
async def audit(limit: int = 50) -> dict[str, Any]:
    """The audit trail: what was scored, under which versions, and who overrode it."""
    try:
        from database.repository import audit_trail, session_scope, summary
    except ImportError as error:  # pragma: no cover
        raise HTTPException(status_code=503, detail="database unavailable") from error

    with session_scope() as session:
        return {
            "summary": summary(session),
            "events": audit_trail(session, limit=min(limit, 500)),
            "disclaimer": "All decisions recorded here are simulated.",
        }


@app.get("/registry", tags=["governance"])
async def registry() -> dict[str, Any]:
    """Phase 23 - what is registered, and which version is actually serving."""
    from credit_risk.governance.registry import registry_state

    return registry_state()


@app.post("/analyst", response_model=AnalystResponse, tags=["analyst"])
async def analyst(request: AnalystRequest) -> AnalystResponse:
    """Phase 27 - explain the platform's own evidence in plain language.

    The assistant retrieves facts from committed evidence files first and phrases
    them second. It refuses lending questions outright, and when retrieval finds
    nothing it answers "unavailable" rather than falling back on general
    knowledge. It never sees the dataset or an applicant record.
    """
    from credit_risk.assistant.analyst import ask

    result = ask(request.question, allow_model=request.use_model)
    return AnalystResponse(**result.to_dict())


@app.get("/monitoring/summary", tags=["ops"])
async def monitoring_summary() -> dict[str, Any]:
    """Latest monitoring snapshot, clearly labelled as simulated."""
    import json

    from credit_risk.config.paths import PATHS

    path = PATHS.reports / "monitoring" / "monitoring.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="no monitoring run recorded - run `python scripts/monitoring.py`",
        )
    record = json.loads(path.read_text(encoding="utf-8"))
    record["disclaimer"] = (
        "SIMULATED MONITORING. This platform has no production traffic; drift is "
        "measured on held-out or deliberately perturbed data."
    )
    return record


# --- CrediFlow customer portal -------------------------------------------------
# The portal API lives in its own module; the built front end (if present) is served
# from the same process so one container runs the whole product. The static mount
# must stay LAST: a mount at "/" would otherwise shadow routes declared after it.
from api.portal import router as portal_router  # noqa: E402

app.include_router(portal_router)

_PORTAL_UI = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if _PORTAL_UI.is_dir():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=_PORTAL_UI, html=True), name="portal-ui")
