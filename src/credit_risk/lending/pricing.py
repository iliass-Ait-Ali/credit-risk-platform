"""Loan arithmetic: annuity payment, amortisation schedule, indicative rate.

Money is :class:`~decimal.Decimal` rounded half-up to the centime, never a float:
a 60-instalment schedule built from floats drifts by cents, and a schedule whose
instalments do not sum to the principal is the kind of defect a customer finds
with a calculator. The final instalment absorbs the rounding residue so the
balance reaches exactly zero.

The rate card is a **simulated product assumption**, not a market quote; it is
the single place to change if the product changes.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")

#: Rate shown while the customer is still choosing an amount, before any decision.
INDICATIVE_ANNUAL_RATE = Decimal("0.105")

#: Annual rate offered per risk band. ``HIGH`` is only reached through a
#: manual-review approval.
RATE_BY_BAND: dict[str, Decimal] = {
    "LOW": Decimal("0.095"),
    "MEDIUM": Decimal("0.105"),
    "HIGH": Decimal("0.125"),
}

PAYMENT_DAY_RANGE = (1, 28)  # 29-31 do not exist in every month


def quantize(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def to_cents(value: Decimal) -> int:
    return int((quantize(value) * 100).to_integral_value())


def from_cents(cents: int) -> Decimal:
    return (Decimal(cents) / 100).quantize(CENT)


def monthly_payment(principal: Decimal | int, annual_rate: Decimal, months: int) -> Decimal:
    """Level monthly instalment of an annuity loan."""
    if months <= 0:
        raise ValueError("months must be positive")
    amount = Decimal(principal)
    if amount <= 0:
        raise ValueError("principal must be positive")
    monthly_rate = Decimal(annual_rate) / 12
    if monthly_rate == 0:
        return quantize(amount / months)
    growth = (1 + monthly_rate) ** months
    return quantize(amount * monthly_rate * growth / (growth - 1))


def max_principal(payment: Decimal, annual_rate: Decimal, months: int) -> Decimal:
    """Largest principal whose level instalment does not exceed ``payment``."""
    if payment <= 0:
        return Decimal(0)
    monthly_rate = Decimal(annual_rate) / 12
    if monthly_rate == 0:
        return payment * months
    return payment * (1 - (1 + monthly_rate) ** -months) / monthly_rate


def add_months(start: date, months: int, day: int | None = None) -> date:
    """``start`` shifted by whole months, clamped to the month's length."""
    index = start.month - 1 + months
    year, month = start.year + index // 12, index % 12 + 1
    wanted = day if day is not None else start.day
    return date(year, month, min(wanted, calendar.monthrange(year, month)[1]))


def first_due_date(start: date, payment_day: int) -> date:
    """First instalment: ``payment_day`` of next month, or the one after if under 15 days away."""
    check_payment_day(payment_day)
    candidate = add_months(start, 1, payment_day)
    if (candidate - start).days < 15:
        candidate = add_months(start, 2, payment_day)
    return candidate


def check_payment_day(day: int) -> None:
    low, high = PAYMENT_DAY_RANGE
    if not low <= day <= high:
        raise ValueError(f"payment day must be between {low} and {high}")


@dataclass(frozen=True)
class ScheduledInstallment:
    number: int
    due_date: date
    amount_cents: int
    principal_cents: int
    interest_cents: int
    balance_after_cents: int


def amortisation_schedule(
    principal: Decimal | int,
    annual_rate: Decimal,
    months: int,
    first_due: date,
) -> list[ScheduledInstallment]:
    """Full schedule; instalments sum to principal plus interest, balance ends at 0."""
    payment = monthly_payment(principal, annual_rate, months)
    monthly_rate = Decimal(annual_rate) / 12
    balance = quantize(Decimal(principal))
    day = first_due.day
    rows: list[ScheduledInstallment] = []
    for number in range(1, months + 1):
        interest = quantize(balance * monthly_rate)
        if number == months:
            principal_part = balance
            amount = principal_part + interest
        else:
            amount = payment
            principal_part = amount - interest
        balance = balance - principal_part
        rows.append(
            ScheduledInstallment(
                number=number,
                due_date=add_months(first_due, number - 1, day),
                amount_cents=to_cents(amount),
                principal_cents=to_cents(principal_part),
                interest_cents=to_cents(interest),
                balance_after_cents=to_cents(balance),
            )
        )
    return rows
