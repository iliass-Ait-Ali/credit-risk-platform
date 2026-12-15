"""CrediFlow customer-portal API (``/v1``).

Thin routing over three things that live elsewhere: the written rules and the
risk model (``credit_risk.lending``), the schema (``database.portal_models``), and
the platform audit trail (``database.repository``). Nothing here decides anything.

**This is a simulation.** Applications are scored and priced, offers can be
"signed" and instalments "paid", but no credit bureau is consulted, no identity is
verified and no money exists. Every response that carries a decision or a balance
says so in its ``disclaimer`` field.
"""

from __future__ import annotations

import hmac
import os
import uuid
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

from credit_risk.lending import form_model
from credit_risk.lending.engine import Decision, decide
from credit_risk.lending.form_model import FormRiskModel
from credit_risk.lending.policy import (
    EMPLOYMENT_STATUSES,
    LOAN_PURPOSES,
    MARITAL_STATUSES,
    TERMS,
    Applicant,
    LendingPolicy,
    LoanRequest,
    Reason,
)
from credit_risk.lending.pricing import (
    INDICATIVE_ANNUAL_RATE,
    RATE_BY_BAND,
    add_months,
    amortisation_schedule,
    first_due_date,
    from_cents,
    monthly_payment,
    to_cents,
)
from credit_risk.utils.logging import get_logger
from database.portal_models import (
    Loan,
    LoanApplication,
    LoanInstallment,
    PortalUser,
    as_utc,
)
from database.repository import (
    payload_digest,
    record_prediction,
    record_review,
    register_model,
    register_policy,
    session_scope,
)
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.portal_auth import (
    authenticate,
    end_session,
    hash_password,
    normalise_email,
    require_csrf_header,
    require_user,
    start_session,
)
from api.portal_schemas import (
    MAX_AMOUNT,
    MIN_AMOUNT,
    AcceptRequest,
    ApplicantOut,
    ApplicationCreate,
    ApplicationOut,
    InstallmentOut,
    LoanOut,
    LoginRequest,
    NotificationOut,
    PaymentDayRequest,
    PayRequest,
    ProfileRequest,
    QuoteOut,
    ReasonOut,
    RegisterRequest,
    ResolveRequest,
    UserOut,
)

logger = get_logger(__name__)

DISCLAIMER = (
    "Demonstration only. CrediFlow is a simulation: no credit bureau is consulted, no "
    "identity is verified, and no money is lent or moved."
)
SUPPORT_EMAIL = "support@crediflow.example"
MAX_APPLICATIONS_PER_DAY = 10

PORTAL_STATE: dict[str, Any] = {"model": None, "policy": LendingPolicy()}

router = APIRouter(prefix="/v1", tags=["portal"], dependencies=[Depends(require_csrf_header)])


def ensure_schema() -> None:
    """Create any missing tables, so the portal also runs on a database that predates it.

    ``create_all`` only adds what is absent; Postgres deployments that manage the schema
    with Alembic already have every table and are untouched.
    """
    from database.repository import init_database

    init_database()


def today() -> date:
    """Indirection so tests can pin the calendar."""
    return datetime.now(UTC).date()


def now() -> datetime:
    return datetime.now(UTC)


def get_model() -> FormRiskModel:
    if PORTAL_STATE["model"] is None:
        try:
            PORTAL_STATE["model"] = FormRiskModel.load()
        except (FileNotFoundError, ValueError) as error:
            logger.error("application model unavailable: %s", error)
            raise HTTPException(
                status_code=503, detail="The decision service is unavailable."
            ) from error
    return PORTAL_STATE["model"]


def _secure_cookie(request: Request) -> bool:
    return request.url.scheme == "https" or os.environ.get("PORTAL_COOKIE_SECURE") == "1"


def _reference(application_id: str) -> str:
    return f"CF-{application_id[:8].upper()}"


# ------------------------------------------------------------------ public ----


@router.get("/config")
def config() -> dict[str, Any]:
    """Everything the UI needs to render forms - one source of truth, not a copy."""
    policy: LendingPolicy = PORTAL_STATE["policy"]
    return {
        "currency": "MAD",
        "min_amount": MIN_AMOUNT,
        "max_amount": MAX_AMOUNT,
        "terms": list(TERMS),
        "purposes": list(LOAN_PURPOSES),
        "employment_statuses": list(EMPLOYMENT_STATUSES),
        "marital_statuses": list(MARITAL_STATUSES),
        "indicative_rate_bp": int(INDICATIVE_ANNUAL_RATE * 10_000),
        "offer_valid_days": policy.offer_valid_days,
        "max_payment_to_income": policy.max_payment_to_income,
        "support_email": SUPPORT_EMAIL,
        "disclaimer": DISCLAIMER,
    }


@router.get("/quote", response_model=QuoteOut)
def quote(
    amount: int = Query(ge=MIN_AMOUNT, le=MAX_AMOUNT),
    term_months: int = Query(),
) -> QuoteOut:
    """Indicative instalment before any decision; the final rate is set at decision."""
    if term_months not in TERMS:
        raise HTTPException(status_code=422, detail=f"term must be one of {list(TERMS)}")
    payment = monthly_payment(Decimal(amount), INDICATIVE_ANNUAL_RATE, term_months)
    total = to_cents(payment * term_months)
    return QuoteOut(
        amount=amount,
        term_months=term_months,
        annual_rate_bp=int(INDICATIVE_ANNUAL_RATE * 10_000),
        monthly_payment_cents=to_cents(payment),
        total_repayable_cents=total,
        total_interest_cents=total - amount * 100,
        note="Estimate only. Your final rate is set when your application is decided.",
    )


# ----------------------------------------------------------------- accounts ----


def _user_out(user: PortalUser) -> UserOut:
    return UserOut(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        phone=user.phone,
        birth_date=user.birth_date,
        cin_hint=user.cin_hint,
    )


@router.post("/auth/register", response_model=UserOut, status_code=201)
def register(body: RegisterRequest, request: Request, response: Response) -> UserOut:
    with session_scope() as db:
        email = normalise_email(body.email)
        if db.scalar(select(PortalUser).where(PortalUser.email == email)) is not None:
            raise HTTPException(status_code=409, detail="An account with this email exists.")
        user = PortalUser(
            email=email, password_hash=hash_password(body.password), full_name=body.full_name
        )
        db.add(user)
        db.flush()
        start_session(db, user, response, _secure_cookie(request))
        return _user_out(user)


@router.post("/auth/login", response_model=UserOut)
def login(body: LoginRequest, request: Request, response: Response) -> UserOut:
    with session_scope() as db:
        user = authenticate(db, body.email, body.password)
        start_session(db, user, response, _secure_cookie(request))
        return _user_out(user)


@router.post("/auth/logout", status_code=204)
def logout(request: Request, response: Response) -> None:
    with session_scope() as db:
        end_session(db, request, response)


@router.get("/me", response_model=UserOut)
def me(request: Request) -> UserOut:
    with session_scope() as db:
        return _user_out(require_user(db, request))


@router.put("/me/profile", response_model=UserOut)
def update_profile(body: ProfileRequest, request: Request) -> UserOut:
    with session_scope() as db:
        user = require_user(db, request)
        user.full_name = body.full_name
        user.phone = body.phone
        user.birth_date = body.birth_date
        user.cin_hint = "•••" + body.cin[-3:]
        return _user_out(user)


# ------------------------------------------------------------- applications ----


def _status(application: LoanApplication) -> str:
    expires = as_utc(application.offer_expires_at)
    if application.status == "approved" and expires is not None and expires < now():
        return "expired"
    return application.status


def _total_repayable(application: LoanApplication) -> int | None:
    if application.rate_bp is None or application.monthly_payment_cents is None:
        return None
    schedule = amortisation_schedule(
        from_cents(application.amount_cents),
        Decimal(application.rate_bp) / 10_000,
        application.term_months,
        first_due_date(today(), 15),
    )
    return sum(row.amount_cents for row in schedule)


def _application_out(application: LoanApplication, *, detail: bool = False) -> ApplicationOut:
    status = _status(application)
    reasons = application.reasons if status == "declined" else []
    applicant = None
    if detail:
        applicant = ApplicantOut(
            full_name=application.full_name,
            birth_date=application.birth_date,
            phone=application.phone,
            email=application.email,
            cin_hint=application.cin_hint,
            marital_status=application.marital_status,
            dependents=application.dependents,
            employment_status=application.employment_status,
            job_title=application.job_title,
            employer_name=application.employer_name,
            employment_years=application.employment_years,
            monthly_income=application.monthly_income_cents // 100,
            additional_income=application.additional_income_cents // 100,
        )
    return ApplicationOut(
        id=application.id,
        reference=_reference(application.id),
        created_at=as_utc(application.created_at),
        status=status,  # type: ignore[arg-type]
        purpose=application.purpose,
        amount_cents=application.amount_cents,
        term_months=application.term_months,
        rate_bp=application.rate_bp,
        monthly_payment_cents=application.monthly_payment_cents,
        total_repayable_cents=_total_repayable(application) if status == "approved" else None,
        reasons=[ReasonOut(**reason) for reason in reasons],
        next_steps=list(application.next_steps) if status == "declined" else [],
        max_affordable_amount=application.max_affordable_amount if status == "declined" else None,
        decided_at=as_utc(application.decided_at),
        offer_expires_at=as_utc(application.offer_expires_at),
        loan_id=application.loan.id if application.loan else None,
        applicant=applicant,
        disclaimer=DISCLAIMER,
    )


def _audit(db: Session, model: FormRiskModel, decision: Decision) -> str | None:
    """Record the model call in the platform audit trail; returns the event id."""
    if decision.score is None or decision.model_features is None:
        return None
    manifest = model.manifest
    model_row = register_model(
        db,
        name=form_model.MODEL_NAME,
        version=model.version,
        stage="challenger",  # never "champion": that stage belongs to the V1 serving model
        artifact_path=str(form_model.artifact_dir() / manifest["artifact"]),
        artifact_sha256=manifest["artifact_sha256"],
        calibration_method="sigmoid",
        feature_schema_version=form_model.FEATURE_SCHEMA_VERSION,
        training_rows=manifest.get("training_rows"),
        notes="form-only model behind the CrediFlow portal; ~0.60 test ROC-AUC",
    )
    policy_row = register_policy(
        db,
        version=model.policy.version,
        review_threshold=model.policy.review_threshold,
        decline_threshold=model.policy.decline_threshold,
        bands=[band.to_dict() for band in model.policy.bands],
        notes=model.policy.notes,
    )
    event_id = str(uuid.uuid4())
    record_prediction(
        db,
        prediction_id=event_id,
        applicant_id=None,
        risk_probability=decision.score.risk,
        risk_band=decision.score.band,
        simulated_decision=decision.score.action,
        model_version_id=model_row.id,
        policy_version_id=policy_row.id,
        feature_schema_version=form_model.FEATURE_SCHEMA_VERSION,
        payload_sha256=payload_digest(decision.model_features),
        source="portal",
        explanation={
            "method": "LightGBM exact TreeSHAP (pred_contrib)",
            "risk_increasing": [
                {"feature": reason.code, "reason": reason.title}
                for reason in decision.score.reasons
            ],
            "risk_reducing": [],
        },
    )
    return event_id


@router.post("/applications", response_model=ApplicationOut)
def create_application(body: ApplicationCreate, request: Request) -> ApplicationOut:
    with session_scope() as db:
        user = require_user(db, request)
        existing = db.scalar(
            select(LoanApplication).where(
                LoanApplication.user_id == user.id,
                LoanApplication.client_request_id == body.client_request_id,
            )
        )
        if existing is not None:  # a double-clicked Submit is one application, not two
            return _application_out(existing, detail=True)
        recent = db.scalar(
            select(func.count())
            .select_from(LoanApplication)
            .where(
                LoanApplication.user_id == user.id,
                LoanApplication.created_at >= now() - timedelta(days=1),
            )
        )
        if (recent or 0) >= MAX_APPLICATIONS_PER_DAY:
            raise HTTPException(status_code=429, detail="Too many applications today.")

        model = get_model()
        policy: LendingPolicy = PORTAL_STATE["policy"]
        p, f, ln = body.personal, body.financial, body.loan
        decision = decide(
            Applicant(
                birth_date=p.birth_date,
                employment_status=f.employment_status,
                employment_years=f.employment_years,
                monthly_income=Decimal(f.monthly_income),
                additional_income=Decimal(f.additional_income),
            ),
            LoanRequest(Decimal(ln.amount), ln.term_months, ln.purpose),
            model=model,
            policy=policy,
            today=today(),
        )
        decided_at = now()
        status = {"APPROVED": "approved", "DECLINED": "declined", "IN_REVIEW": "in_review"}[
            decision.outcome
        ]
        application = LoanApplication(
            user_id=user.id,
            client_request_id=body.client_request_id,
            full_name=p.full_name,
            birth_date=p.birth_date,
            phone=p.phone,
            email=p.email,
            cin_hint="•••" + p.cin[-3:],
            marital_status=f.marital_status,
            dependents=f.dependents,
            employment_status=f.employment_status,
            job_title=f.job_title,
            employer_name=f.employer_name,
            employment_years=f.employment_years,
            monthly_income_cents=f.monthly_income * 100,
            additional_income_cents=f.additional_income * 100,
            purpose=ln.purpose,
            amount_cents=ln.amount * 100,
            term_months=ln.term_months,
            status=status,
            rate_bp=int(decision.annual_rate * 10_000) if decision.annual_rate else None,
            monthly_payment_cents=(
                to_cents(decision.monthly_payment) if decision.outcome == "APPROVED" else None
            ),
            reasons=[reason.to_dict() for reason in decision.reasons],
            next_steps=list(decision.next_steps),
            max_affordable_amount=decision.max_affordable_amount,
            payment_to_income=decision.payment_to_income,
            risk_probability=decision.score.risk if decision.score else None,
            risk_band=decision.score.band if decision.score else None,
            model_version=model.version if decision.score else None,
            lending_policy_version=decision.lending_policy_version,
            model_policy_version=decision.score.policy_version if decision.score else None,
            decided_at=None if decision.outcome == "IN_REVIEW" else decided_at,
            offer_expires_at=(
                decided_at + timedelta(days=policy.offer_valid_days)
                if decision.outcome == "APPROVED"
                else None
            ),
        )
        db.add(application)
        db.flush()
        application.prediction_event_id = _audit(db, model, decision)
        # keep the profile current so the next application is prefilled
        user.phone, user.birth_date, user.cin_hint = p.phone, p.birth_date, application.cin_hint
        return _application_out(application, detail=True)


@router.get("/applications", response_model=list[ApplicationOut])
def list_applications(request: Request) -> list[ApplicationOut]:
    with session_scope() as db:
        user = require_user(db, request)
        rows = db.scalars(
            select(LoanApplication)
            .where(LoanApplication.user_id == user.id)
            .order_by(LoanApplication.created_at.desc())
        ).all()
        return [_application_out(row) for row in rows]


def _owned_application(db: Session, request: Request, application_id: str) -> LoanApplication:
    user = require_user(db, request)
    application = db.get(LoanApplication, application_id)
    if application is None or application.user_id != user.id:
        raise HTTPException(status_code=404, detail="Application not found.")
    return application


@router.get("/applications/{application_id}", response_model=ApplicationOut)
def get_application(application_id: str, request: Request) -> ApplicationOut:
    with session_scope() as db:
        return _application_out(_owned_application(db, request, application_id), detail=True)


# -------------------------------------------------------------------- loans ----


def _loan_out(loan: Loan) -> LoanOut:
    current = today()
    installments = list(loan.installments)
    unpaid = [row for row in installments if row.paid_at is None]
    next_number = unpaid[0].number if unpaid else None
    rows = []
    for row in installments:
        if row.paid_at is not None:
            status = "paid"
        elif row.due_date < current:
            status = "overdue"
        else:
            status = "upcoming"
        rows.append(
            InstallmentOut(
                number=row.number,
                due_date=row.due_date,
                amount_cents=row.amount_cents,
                principal_cents=row.principal_cents,
                interest_cents=row.interest_cents,
                balance_after_cents=row.balance_after_cents,
                paid_at=as_utc(row.paid_at),
                status=status,  # type: ignore[arg-type]
                payable=row.number == next_number,
            )
        )
    repaid = sum(row.amount_cents for row in installments if row.paid_at is not None)
    return LoanOut(
        id=loan.id,
        application_id=loan.application_id,
        purpose=loan.application.purpose,
        status=loan.status,  # type: ignore[arg-type]
        principal_cents=loan.principal_cents,
        term_months=loan.term_months,
        rate_bp=loan.rate_bp,
        monthly_payment_cents=loan.monthly_payment_cents,
        payment_day=loan.payment_day,
        start_date=loan.start_date,
        signed_at=as_utc(loan.signed_at),
        repaid_cents=repaid,
        repaid_installments=len(installments) - len(unpaid),
        remaining_cents=sum(row.amount_cents for row in unpaid),
        remaining_installments=len(unpaid),
        next_due_date=unpaid[0].due_date if unpaid else None,
        next_installment_number=next_number,
        installments=rows,
        disclaimer=DISCLAIMER,
    )


def _owned_loan(db: Session, request: Request, loan_id: str) -> Loan:
    user = require_user(db, request)
    loan = db.get(Loan, loan_id)
    if loan is None or loan.user_id != user.id:
        raise HTTPException(status_code=404, detail="Loan not found.")
    return loan


@router.post("/applications/{application_id}/accept", response_model=LoanOut, status_code=201)
def accept_offer(application_id: str, body: AcceptRequest, request: Request) -> LoanOut:
    """Sign the agreement. In this demonstration 'disbursed' is a label, not a transfer."""
    with session_scope() as db:
        application = _owned_application(db, request, application_id)
        if application.loan is not None:
            raise HTTPException(status_code=409, detail="This offer has already been accepted.")
        status = _status(application)
        if status == "expired":
            raise HTTPException(status_code=409, detail="This offer has expired.")
        if status != "approved" or application.rate_bp is None:
            raise HTTPException(status_code=409, detail="This application has no open offer.")
        typed = " ".join(body.signature_name.split()).casefold()
        if typed != " ".join(application.full_name.split()).casefold():
            raise HTTPException(
                status_code=422,
                detail="Type your full name exactly as it appears on your application.",
            )
        start = today()
        schedule = amortisation_schedule(
            from_cents(application.amount_cents),
            Decimal(application.rate_bp) / 10_000,
            application.term_months,
            first_due_date(start, body.payment_day),
        )
        loan = Loan(
            application_id=application.id,
            user_id=application.user_id,
            principal_cents=application.amount_cents,
            term_months=application.term_months,
            rate_bp=application.rate_bp,
            monthly_payment_cents=schedule[0].amount_cents,
            payment_day=body.payment_day,
            start_date=start,
            signed_name=body.signature_name.strip(),
            installments=[
                LoanInstallment(
                    number=row.number,
                    due_date=row.due_date,
                    amount_cents=row.amount_cents,
                    principal_cents=row.principal_cents,
                    interest_cents=row.interest_cents,
                    balance_after_cents=row.balance_after_cents,
                )
                for row in schedule
            ],
        )
        application.status = "accepted"
        db.add(loan)
        db.flush()
        return _loan_out(loan)


@router.get("/loans", response_model=list[LoanOut])
def list_loans(request: Request) -> list[LoanOut]:
    with session_scope() as db:
        user = require_user(db, request)
        rows = db.scalars(
            select(Loan).where(Loan.user_id == user.id).order_by(Loan.signed_at.desc())
        ).all()
        return [_loan_out(row) for row in rows]


@router.get("/loans/{loan_id}", response_model=LoanOut)
def get_loan(loan_id: str, request: Request) -> LoanOut:
    with session_scope() as db:
        return _loan_out(_owned_loan(db, request, loan_id))


@router.post("/loans/{loan_id}/payments", response_model=LoanOut)
def pay_installment(loan_id: str, body: PayRequest, request: Request) -> LoanOut:
    """Mark the next unpaid instalment paid. Instalments are settled strictly in order."""
    with session_scope() as db:
        loan = _owned_loan(db, request, loan_id)
        unpaid = [row for row in loan.installments if row.paid_at is None]
        if not unpaid:
            raise HTTPException(status_code=409, detail="This loan is fully repaid.")
        if unpaid[0].number != body.installment_number:
            raise HTTPException(
                status_code=409,
                detail=f"Instalment {unpaid[0].number} is the next one due.",
            )
        unpaid[0].paid_at = now()
        if len(unpaid) == 1:
            loan.status = "closed"
        db.flush()
        return _loan_out(loan)


@router.post("/loans/{loan_id}/payment-day", response_model=LoanOut)
def change_payment_day(loan_id: str, body: PaymentDayRequest, request: Request) -> LoanOut:
    """Move the remaining instalments to another day of the month."""
    with session_scope() as db:
        loan = _owned_loan(db, request, loan_id)
        unpaid = [row for row in loan.installments if row.paid_at is None]
        if not unpaid:
            raise HTTPException(status_code=409, detail="This loan is fully repaid.")
        first = add_months(unpaid[0].due_date, 0, body.day)
        if first < today():
            first = add_months(first, 1, body.day)
        for offset, row in enumerate(unpaid):
            row.due_date = add_months(first, offset, body.day)
        loan.payment_day = body.day
        db.flush()
        return _loan_out(loan)


# ------------------------------------------------------------ notifications ----


@router.get("/notifications", response_model=list[NotificationOut])
def notifications(request: Request) -> list[NotificationOut]:
    """Derived from real records on each call; nothing is stored or invented."""
    items: list[NotificationOut] = []
    current = today()
    with session_scope() as db:
        user = require_user(db, request)
        applications = db.scalars(
            select(LoanApplication)
            .where(LoanApplication.user_id == user.id)
            .order_by(LoanApplication.created_at.desc())
            .limit(10)
        ).all()
        for row in applications:
            link = f"/applications/{row.id}"
            at = as_utc(row.decided_at or row.created_at)
            ref = _reference(row.id)
            if row.status == "in_review":
                items.append(
                    NotificationOut(
                        id=f"review-{row.id}",
                        kind="review",
                        at=at,
                        link=link,
                        title="Application under review",
                        body=f"{ref} needs a manual check: expect news in 1-2 business days.",
                    )
                )
            elif row.status in ("approved", "accepted", "declined"):
                approved = row.status != "declined"
                items.append(
                    NotificationOut(
                        id=f"decision-{row.id}",
                        kind="decision",
                        at=at,
                        link=link,
                        title="Application approved" if approved else "Application decision",
                        body=f"{ref} was {'approved' if approved else 'not approved'}.",
                    )
                )
        for loan in db.scalars(select(Loan).where(Loan.user_id == user.id)).all():
            nxt = next((row for row in loan.installments if row.paid_at is None), None)
            if nxt is None:
                continue
            at = datetime.combine(nxt.due_date, datetime.min.time(), tzinfo=UTC)
            if nxt.due_date < current:
                items.append(
                    NotificationOut(
                        id=f"overdue-{loan.id}-{nxt.number}",
                        kind="payment_overdue",
                        at=at,
                        link=f"/loans/{loan.id}",
                        title="Payment overdue",
                        body=f"Instalment {nxt.number} was due on {nxt.due_date.isoformat()}.",
                    )
                )
            elif (nxt.due_date - current).days <= 7:
                items.append(
                    NotificationOut(
                        id=f"due-{loan.id}-{nxt.number}",
                        kind="payment_due",
                        at=at,
                        link=f"/loans/{loan.id}",
                        title="Payment due soon",
                        body=f"Instalment {nxt.number} is due on {nxt.due_date.isoformat()}.",
                    )
                )
    return sorted(items, key=lambda item: item.at, reverse=True)[:8]


# -------------------------------------------------------------- review queue ----


def require_admin(request: Request) -> None:
    """Review-queue access: a shared key from the environment, disabled when unset."""
    expected = os.environ.get("CREDIFLOW_ADMIN_KEY")
    if not expected:
        raise HTTPException(status_code=404, detail="Not found.")
    supplied = request.headers.get("x-admin-key", "")
    if not hmac.compare_digest(supplied.encode(), expected.encode()):
        raise HTTPException(status_code=403, detail="Forbidden.")


@router.get("/admin/applications", dependencies=[Depends(require_admin)])
def admin_queue() -> list[dict[str, Any]]:
    """Applications waiting for a human, including the internal model reasons."""
    with session_scope() as db:
        rows = db.scalars(
            select(LoanApplication)
            .where(LoanApplication.status == "in_review")
            .order_by(LoanApplication.created_at)
        ).all()
        return [
            {
                "id": row.id,
                "reference": _reference(row.id),
                "created_at": as_utc(row.created_at).isoformat(),
                "purpose": row.purpose,
                "amount": row.amount_cents // 100,
                "term_months": row.term_months,
                "payment_to_income": row.payment_to_income,
                "risk_probability": row.risk_probability,
                "risk_band": row.risk_band,
                "internal_reasons": row.reasons,
            }
            for row in rows
        ]


@router.post("/admin/applications/{application_id}/resolve", dependencies=[Depends(require_admin)])
def admin_resolve(application_id: str, body: ResolveRequest) -> dict[str, Any]:
    policy: LendingPolicy = PORTAL_STATE["policy"]
    with session_scope() as db:
        application = db.get(LoanApplication, application_id)
        if application is None:
            raise HTTPException(status_code=404, detail="Application not found.")
        if application.status != "in_review":
            raise HTTPException(status_code=409, detail="Application is not awaiting review.")
        decided_at = now()
        if body.decision == "approve":
            rate = RATE_BY_BAND["HIGH"]
            payment = monthly_payment(
                from_cents(application.amount_cents), rate, application.term_months
            )
            income = policy.assessed_income(
                Applicant(
                    birth_date=application.birth_date,
                    employment_status=application.employment_status,
                    employment_years=application.employment_years,
                    monthly_income=from_cents(application.monthly_income_cents),
                    additional_income=from_cents(application.additional_income_cents),
                )
            )
            if float(payment / income) > policy.max_payment_to_income:
                raise HTTPException(
                    status_code=409,
                    detail="At the review rate the instalment exceeds the affordability ceiling.",
                )
            application.status = "approved"
            application.rate_bp = int(rate * 10_000)
            application.monthly_payment_cents = to_cents(payment)
            application.offer_expires_at = decided_at + timedelta(days=policy.offer_valid_days)
            application.reasons, application.next_steps = [], []
        else:
            application.status = "declined"
            application.reasons = [
                Reason(
                    "REVIEW_DECLINE",
                    "We could not approve your application after a manual review",
                    "Contact support for details.",
                ).to_dict()
            ]
            application.next_steps = ["Contact support", "Reapply after a few months"]
        application.decided_at = decided_at
        application.resolved_by = body.reviewer
        application.resolution_note = body.note
        if application.prediction_event_id:
            record_review(
                db,
                prediction_id=application.prediction_event_id,
                reviewer=body.reviewer,
                new_decision="ACCEPT" if body.decision == "approve" else "DECLINE",
                reason=body.note,
            )
        return {"id": application.id, "status": application.status}
