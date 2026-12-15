"""The written eligibility and affordability rules."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from credit_risk.lending.policy import Applicant, LendingPolicy, LoanRequest

TODAY = date(2026, 10, 7)
POLICY = LendingPolicy()


def applicant(**overrides) -> Applicant:
    base = dict(
        birth_date=date(1992, 5, 14),
        employment_status="Salaried Employee",
        employment_years=4.0,
        monthly_income=Decimal(18_000),
        additional_income=Decimal(0),
    )
    base.update(overrides)
    return Applicant(**base)


def request(amount=200_000, term=60) -> LoanRequest:
    return LoanRequest(Decimal(amount), term, "Personal Loan")


def codes(result) -> set[str]:
    return {reason.code for reason in result.reasons}


def test_the_mockup_applicant_passes():
    result = POLICY.evaluate(applicant(), request(), TODAY)
    assert result.passed
    assert 0.23 < result.payment_to_income < 0.25  # 4,299 / 18,000


def test_unaffordable_loan_is_declined_for_a_stated_number():
    # 5,000 MAD/month asking 400,000 MAD over 60 months: the case the raw Home Credit
    # model approved at ~3% risk
    result = POLICY.evaluate(applicant(monthly_income=Decimal(5_000)), request(400_000), TODAY)
    assert "PAYMENT_TO_INCOME" in codes(result)
    assert result.payment_to_income > 1.0
    assert result.reasons[0].title == "Insufficient income relative to requested amount"


def test_payment_to_income_boundary_is_inclusive_at_forty_percent():
    income = Decimal(10_000)
    just_inside = POLICY.affordable_amount(income, 60, Decimal("0.105"))
    assert just_inside is not None
    assert POLICY.evaluate(applicant(monthly_income=income), request(just_inside), TODAY).passed
    over = just_inside + 30_000
    assert "PAYMENT_TO_INCOME" in codes(
        POLICY.evaluate(applicant(monthly_income=income), request(over), TODAY)
    )


def test_affordable_amount_is_a_5000_step_inside_the_limits():
    amount = POLICY.affordable_amount(Decimal(18_000), 60, Decimal("0.105"))
    assert amount is not None and amount % 5_000 == 0
    assert 10_000 <= amount <= 500_000
    assert POLICY.affordable_amount(Decimal(500), 12, Decimal("0.105")) is None


def test_additional_income_counts_at_half():
    assert POLICY.assessed_income(applicant(additional_income=Decimal(4_000))) == Decimal(20_000)


@pytest.mark.parametrize("status", ["Unemployed", "Student"])
def test_ineligible_employment_statuses(status):
    result = POLICY.evaluate(applicant(employment_status=status), request(50_000, 24), TODAY)
    assert "EMPLOYMENT_STATUS" in codes(result)


def test_minimum_employment_depends_on_status():
    assert "EMPLOYMENT_TOO_SHORT" in codes(
        POLICY.evaluate(applicant(employment_years=0.25), request(50_000, 24), TODAY)
    )
    assert "EMPLOYMENT_TOO_SHORT" in codes(
        POLICY.evaluate(
            applicant(employment_status="Self-employed", employment_years=0.75),
            request(50_000, 24),
            TODAY,
        )
    )
    retired = applicant(employment_status="Retired", employment_years=0.0)
    assert "EMPLOYMENT_TOO_SHORT" not in codes(POLICY.evaluate(retired, request(50_000, 24), TODAY))


def test_income_floor():
    result = POLICY.evaluate(applicant(monthly_income=Decimal(2_500)), request(10_000, 12), TODAY)
    assert "INCOME_BELOW_MINIMUM" in codes(result)


def test_minors_are_declined_with_a_plain_reason():
    result = POLICY.evaluate(applicant(birth_date=date(2010, 1, 1)), request(50_000, 24), TODAY)
    assert "UNDER_MINIMUM_AGE" in codes(result)


def test_term_limit_is_not_expressed_as_an_age_reason():
    older = applicant(birth_date=date(1953, 1, 1))  # 73.8; a 60-month loan runs past 75
    result = POLICY.evaluate(older, request(50_000, 60), TODAY)
    assert "TERM_TOO_LONG" in codes(result)
    assert POLICY.evaluate(older, request(50_000, 12), TODAY).passed


def test_no_decline_reason_names_a_protected_attribute():
    forbidden = ("age", "gender", "sex", "married", "single", "children", "family", "old", "young")
    worst = applicant(
        birth_date=date(1950, 1, 1),
        employment_status="Unemployed",
        employment_years=0.0,
        monthly_income=Decimal(1_000),
    )
    result = POLICY.evaluate(worst, request(500_000, 60), TODAY)
    assert len(result.reasons) >= 3
    text = " ".join(f"{r.title} {r.advice}".lower() for r in result.reasons)
    for word in forbidden:
        assert f" {word} " not in f" {text} ", f"decline reason mentions {word!r}"


def test_next_steps_follow_the_reasons():
    result = POLICY.evaluate(applicant(monthly_income=Decimal(5_000)), request(300_000, 36), TODAY)
    steps = POLICY.next_steps(result.reasons, request(300_000, 36), Decimal(0))
    assert "Apply with a lower loan amount" in steps
    assert "Increase the loan term" in steps
    assert "Provide additional income information" in steps
    assert len(steps) == len(set(steps))
    # no "increase the term" advice when already at the longest term
    at_max = POLICY.next_steps(result.reasons, request(300_000, 60), Decimal(0))
    assert "Increase the loan term" not in at_max
