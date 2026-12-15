"""Written eligibility and affordability rules (``lending-policy-v1``).

A statistical model cannot tell that a 5,000 MAD/month salary does not support a
400,000 MAD loan: the Home Credit model scores that applicant at ~3% risk when it
is given only the form's fields, because everything it actually relies on (bureau
history, external scores) is absent. Affordability is therefore decided by
explicit rules *before* any model is consulted, and the model ranks risk only
among applicants who can afford the repayment.

Design constraints, all deliberate:

- **Rules are stated numbers, not learned ones.** Each threshold is a named
  constant a risk officer can read, challenge and change. Values are product
  assumptions for this demonstration, not Bank Al-Maghrib or any lender's policy.
- **Reasons never cite protected attributes.** Age, gender and family status are
  not used to decline anyone and never appear in a decline reason. The only
  age-related control is a maximum *term*, expressed to the customer as a term
  limit. Marital status and dependants are collected on the form but play no part
  in any decision.
- **Every decline reason carries something the customer can act on.**
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from credit_risk.lending.pricing import (
    INDICATIVE_ANNUAL_RATE,
    max_principal,
    monthly_payment,
)

#: Form label -> Home Credit ``NAME_INCOME_TYPE`` used by the risk model.
EMPLOYMENT_STATUSES: dict[str, str] = {
    "Salaried Employee": "Working",
    "Civil Servant": "State servant",
    "Self-employed": "Commercial associate",
    "Retired": "Pensioner",
    "Unemployed": "Unemployed",
    "Student": "Student",
}
INELIGIBLE_STATUSES = frozenset({"Unemployed", "Student"})
LOAN_PURPOSES = ("Personal Loan", "Auto Loan", "Home Improvement")
TERMS = (12, 24, 36, 48, 60)
MARITAL_STATUSES = ("Single", "Married", "Divorced", "Widowed")


@dataclass(frozen=True)
class Reason:
    """One decline/review reason, in the words shown to the customer."""

    code: str
    title: str
    advice: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "title": self.title, "advice": self.advice}


@dataclass(frozen=True)
class Applicant:
    birth_date: date
    employment_status: str
    employment_years: float
    monthly_income: Decimal
    additional_income: Decimal = Decimal(0)


@dataclass(frozen=True)
class LoanRequest:
    amount: Decimal
    term_months: int
    purpose: str


@dataclass(frozen=True)
class RuleResult:
    """Outcome of the written rules for one application."""

    reasons: tuple[Reason, ...]
    assessed_income: Decimal
    payment: Decimal
    payment_to_income: float
    max_affordable_amount: int | None
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.reasons


def age_in_years(birth_date: date, today: date) -> float:
    return (today - birth_date).days / 365.25


@dataclass(frozen=True)
class LendingPolicy:
    version: str = "lending-policy-v1"
    min_amount: int = 10_000
    max_amount: int = 500_000
    min_age: int = 18
    #: Applicant age plus term may not exceed this; shown to customers as a term limit.
    max_age_at_maturity: int = 75
    min_monthly_income: int = 3_000
    #: Instalment as a share of assessed monthly income; 40% is a common
    #: debt-service ceiling in consumer lending.
    max_payment_to_income: float = 0.40
    #: Share of unverified additional income that is *not* counted.
    additional_income_haircut: float = 0.5
    offer_valid_days: int = 30
    min_employment_years: dict[str, float] = field(
        default_factory=lambda: {
            "Working": 0.5,
            "State servant": 0.5,
            "Commercial associate": 1.0,
            "Pensioner": 0.0,
        }
    )

    def assessed_income(self, applicant: Applicant) -> Decimal:
        counted = Decimal(1) - Decimal(str(self.additional_income_haircut))
        return applicant.monthly_income + applicant.additional_income * counted

    def affordable_amount(
        self, assessed_income: Decimal, term_months: int, annual_rate: Decimal
    ) -> int | None:
        """Largest 5,000-MAD step whose instalment fits the payment-to-income ceiling."""
        ceiling = assessed_income * Decimal(str(self.max_payment_to_income))
        raw = int(max_principal(ceiling, annual_rate, term_months))
        stepped = min(raw // 5_000 * 5_000, self.max_amount)
        return stepped if stepped >= self.min_amount else None

    def evaluate(
        self,
        applicant: Applicant,
        loan: LoanRequest,
        today: date,
        annual_rate: Decimal = INDICATIVE_ANNUAL_RATE,
    ) -> RuleResult:
        reasons: list[Reason] = []
        age = age_in_years(applicant.birth_date, today)
        income = self.assessed_income(applicant)
        payment = monthly_payment(loan.amount, annual_rate, loan.term_months)
        ratio = float(payment / income) if income > 0 else float("inf")

        if age < self.min_age:
            reasons.append(
                Reason(
                    "UNDER_MINIMUM_AGE",
                    "You must be at least 18 to apply",
                    "You can apply once you reach the minimum age.",
                )
            )
        if applicant.employment_status in INELIGIBLE_STATUSES:
            reasons.append(
                Reason(
                    "EMPLOYMENT_STATUS",
                    "Your employment status is not eligible for this product",
                    "Apply again once you have a regular income source.",
                )
            )
        else:
            minimum = self.min_employment_years.get(
                EMPLOYMENT_STATUSES.get(applicant.employment_status, ""), 0.5
            )
            if applicant.employment_years < minimum:
                reasons.append(
                    Reason(
                        "EMPLOYMENT_TOO_SHORT",
                        "Your current employment history is too short",
                        "Reapply once you have been in your current activity for longer.",
                    )
                )
        if applicant.monthly_income < self.min_monthly_income:
            reasons.append(
                Reason(
                    "INCOME_BELOW_MINIMUM",
                    "Declared income is below the minimum for this product",
                    "Include any additional regular income in your application.",
                )
            )
        if age >= self.min_age and age + loan.term_months / 12 > self.max_age_at_maturity:
            reasons.append(
                Reason(
                    "TERM_TOO_LONG",
                    "The requested term is longer than this application allows",
                    "Choose a shorter loan term.",
                )
            )
        if ratio > self.max_payment_to_income:
            reasons.append(
                Reason(
                    "PAYMENT_TO_INCOME",
                    "Insufficient income relative to requested amount",
                    "Apply for a lower amount or a longer term.",
                )
            )

        return RuleResult(
            reasons=tuple(reasons),
            assessed_income=income,
            payment=payment,
            payment_to_income=ratio,
            max_affordable_amount=self.affordable_amount(income, loan.term_months, annual_rate),
            metrics={"age_years": round(age, 2), "payment_to_income": round(ratio, 4)},
        )

    def next_steps(
        self, reasons: tuple[Reason, ...], loan: LoanRequest, additional_income: Decimal
    ) -> list[str]:
        """Concrete things the customer can do, derived from the reasons given."""
        codes = {reason.code for reason in reasons}
        steps: list[str] = []
        if "PAYMENT_TO_INCOME" in codes:
            steps.append("Apply with a lower loan amount")
            if loan.term_months < max(TERMS):
                steps.append("Increase the loan term")
            if additional_income == 0:
                steps.append("Provide additional income information")
        if "TERM_TOO_LONG" in codes:
            steps.append("Choose a shorter loan term")
        if "INCOME_BELOW_MINIMUM" in codes and additional_income == 0:
            steps.append("Provide additional income information")
        if "EMPLOYMENT_TOO_SHORT" in codes or "EMPLOYMENT_STATUS" in codes:
            steps.append("Reapply after a few months")
        if not steps:
            steps.append("Reapply after a few months")
        # keep order, drop duplicates
        return list(dict.fromkeys(steps))
