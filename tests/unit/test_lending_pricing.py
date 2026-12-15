"""Loan arithmetic: the numbers a customer can check with a calculator."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from credit_risk.lending.pricing import (
    INDICATIVE_ANNUAL_RATE,
    add_months,
    amortisation_schedule,
    first_due_date,
    max_principal,
    monthly_payment,
    to_cents,
)

RATE = Decimal("0.105")


def test_known_annuity_payment():
    # 200,000 MAD over 60 months at 10.5% p.a. Checked independently: 60 payments of
    # 4,298.78 leave 0.01 outstanding, whereas 4,298.74 would leave 3.14 unpaid.
    assert monthly_payment(200_000, RATE, 60) == Decimal("4298.78")


def test_zero_rate_is_straight_division():
    assert monthly_payment(12_000, Decimal(0), 12) == Decimal("1000.00")


@pytest.mark.parametrize("months", [12, 24, 36, 48, 60])
@pytest.mark.parametrize("principal", [10_000, 77_777, 200_000, 500_000])
def test_schedule_is_exact(principal, months):
    rows = amortisation_schedule(principal, RATE, months, date(2026, 11, 15))
    assert len(rows) == months
    assert rows[-1].balance_after_cents == 0
    # the cents must add up: principal parts sum to the principal, exactly
    assert sum(row.principal_cents for row in rows) == principal * 100
    assert all(row.amount_cents == row.principal_cents + row.interest_cents for row in rows)
    # balances fall monotonically
    balances = [row.balance_after_cents for row in rows]
    assert balances == sorted(balances, reverse=True)
    # only the last instalment may differ from the level payment, and only by rounding
    level = rows[0].amount_cents
    assert all(row.amount_cents == level for row in rows[:-1])
    assert abs(rows[-1].amount_cents - level) < 100 * months // 10 + 100


def test_schedule_dates_keep_the_payment_day():
    rows = amortisation_schedule(50_000, RATE, 14, date(2026, 12, 28))
    assert {row.due_date.day for row in rows} == {28}
    assert rows[0].due_date == date(2026, 12, 28)
    assert rows[2].due_date == date(2027, 2, 28)
    assert rows[13].due_date == date(2028, 1, 28)


def test_add_months_clamps_to_month_length():
    assert add_months(date(2026, 1, 31), 1) == date(2026, 2, 28)
    assert add_months(date(2028, 1, 31), 1) == date(2028, 2, 29)  # leap year
    assert add_months(date(2026, 11, 30), 3) == date(2027, 2, 28)
    assert add_months(date(2026, 12, 15), 1) == date(2027, 1, 15)


def test_first_due_date_is_at_least_two_weeks_out():
    assert first_due_date(date(2026, 10, 7), 15) == date(2026, 11, 15)
    # next month's 1st is only 2 days away from Oct 30 -> skip a month
    assert first_due_date(date(2026, 10, 30), 1) == date(2026, 12, 1)
    with pytest.raises(ValueError):
        first_due_date(date(2026, 10, 7), 31)


def test_max_principal_inverts_payment():
    payment = monthly_payment(200_000, RATE, 60)
    assert abs(max_principal(payment, RATE, 60) - 200_000) < Decimal("1")
    assert max_principal(Decimal(0), RATE, 60) == 0


def test_cents_round_half_up():
    assert to_cents(Decimal("0.005")) == 1
    assert to_cents(Decimal("4298.735")) == 429874


def test_rejects_nonsense():
    with pytest.raises(ValueError):
        monthly_payment(100_000, RATE, 0)
    with pytest.raises(ValueError):
        monthly_payment(0, RATE, 12)
    assert INDICATIVE_ANNUAL_RATE == RATE
