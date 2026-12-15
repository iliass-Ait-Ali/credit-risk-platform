"""One application in, one decision out.

Order matters and is the whole design:

1. **Written rules first** (eligibility and affordability). A failure here is a
   decline whose reason is a stated, checkable number; the model is never asked.
2. **Then the risk model**, which only *ranks* applicants who can afford the
   repayment: it prices them (low/medium band) or routes the riskiest to a human.
   It never declines on its own - at ~0.60 AUC it cannot justify refusing someone.
3. **Price, then re-check affordability at the priced rate**, so an offer is never
   made whose instalment breaks the ceiling the customer was told about.

Everything returned is simulated; nothing here is connected to a lender.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal

from credit_risk.lending import form_model
from credit_risk.lending.form_model import FormRiskModel, FormScore
from credit_risk.lending.policy import (
    EMPLOYMENT_STATUSES,
    Applicant,
    LendingPolicy,
    LoanRequest,
    Reason,
)
from credit_risk.lending.pricing import (
    INDICATIVE_ANNUAL_RATE,
    RATE_BY_BAND,
    monthly_payment,
)

Outcome = Literal["APPROVED", "DECLINED", "IN_REVIEW"]


@dataclass(frozen=True)
class Decision:
    outcome: Outcome
    #: shown to the customer on a decline; internal-only when ``IN_REVIEW``
    reasons: tuple[Reason, ...]
    next_steps: tuple[str, ...]
    annual_rate: Decimal | None
    monthly_payment: Decimal | None
    payment_to_income: float
    max_affordable_amount: int | None
    lending_policy_version: str
    score: FormScore | None = None
    model_features: dict | None = None


def decide(
    applicant: Applicant,
    loan: LoanRequest,
    *,
    model: FormRiskModel,
    policy: LendingPolicy,
    today: date,
) -> Decision:
    rules = policy.evaluate(applicant, loan, today, INDICATIVE_ANNUAL_RATE)
    if not rules.passed:
        return Decision(
            outcome="DECLINED",
            reasons=rules.reasons,
            next_steps=tuple(policy.next_steps(rules.reasons, loan, applicant.additional_income)),
            annual_rate=None,
            monthly_payment=None,
            payment_to_income=rules.payment_to_income,
            max_affordable_amount=rules.max_affordable_amount,
            lending_policy_version=policy.version,
        )

    features = form_model.application_features(
        income_type=EMPLOYMENT_STATUSES[applicant.employment_status],
        assessed_monthly_income=float(rules.assessed_income),
        amount=float(loan.amount),
        payment=float(rules.payment),
        employment_years=applicant.employment_years,
    )
    score = model.score(features)

    if score.action == "MANUAL_REVIEW":
        return Decision(
            outcome="IN_REVIEW",
            reasons=score.reasons,
            next_steps=(),
            annual_rate=None,
            monthly_payment=rules.payment,
            payment_to_income=rules.payment_to_income,
            max_affordable_amount=rules.max_affordable_amount,
            lending_policy_version=policy.version,
            score=score,
            model_features=features,
        )

    rate = RATE_BY_BAND[score.band]
    payment = monthly_payment(loan.amount, rate, loan.term_months)
    # The offer is made at the priced rate, so the ceiling must hold there too.
    ratio = float(payment / rules.assessed_income)
    if ratio > policy.max_payment_to_income:
        priced = policy.evaluate(applicant, loan, today, rate)
        return Decision(
            outcome="DECLINED",
            reasons=priced.reasons,
            next_steps=tuple(policy.next_steps(priced.reasons, loan, applicant.additional_income)),
            annual_rate=None,
            monthly_payment=None,
            payment_to_income=ratio,
            max_affordable_amount=priced.max_affordable_amount,
            lending_policy_version=policy.version,
            score=score,
            model_features=features,
        )
    return Decision(
        outcome="APPROVED",
        reasons=(),
        next_steps=(),
        annual_rate=rate,
        monthly_payment=payment,
        payment_to_income=ratio,
        max_affordable_amount=rules.max_affordable_amount,
        lending_policy_version=policy.version,
        score=score,
        model_features=features,
    )
