"""Request/response contracts for the CrediFlow customer portal.

Validation is strict for the same reason as the scoring API: a malformed
application must be rejected with a reason, never coerced into a decision. Whole
dirhams come in; exact **centimes** go out (``*_cents``), so the browser never
does money arithmetic on floats.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Literal

from credit_risk.lending.policy import (
    EMPLOYMENT_STATUSES,
    LOAN_PURPOSES,
    MARITAL_STATUSES,
    TERMS,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$")
_CIN = re.compile(r"^[A-Za-z]{1,2}\d{5,6}$")
_PHONE = re.compile(r"^\+\d{8,15}$")
_MA_MOBILE = re.compile(r"^\+212[567]\d{8}$")

MIN_AMOUNT, MAX_AMOUNT = 10_000, 500_000
MAX_INCOME = 1_000_000


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def valid_email(value: str) -> str:
    value = value.strip()
    if not _EMAIL.match(value) or len(value) > 254:
        raise ValueError("enter a valid email address")
    return value


def valid_phone(value: str) -> str:
    value = re.sub(r"[\s.\-()]", "", value)
    if not _PHONE.match(value):
        raise ValueError("enter the phone number with its country code, e.g. +212612345678")
    if value.startswith("+212") and not _MA_MOBILE.match(value):
        raise ValueError("a Moroccan mobile number has 9 digits and starts with 5, 6 or 7")
    return value


def valid_name(value: str) -> str:
    value = re.sub(r"\s+", " ", value.strip())
    if not 3 <= len(value) <= 120 or not re.search(r"[^\W\d_]", value):
        raise ValueError("enter your full name")
    return value


# ----------------------------------------------------------------- accounts ----


class RegisterRequest(Strict):
    email: str
    password: str = Field(min_length=8, max_length=128)
    full_name: str

    _email = field_validator("email")(valid_email)
    _name = field_validator("full_name")(valid_name)

    @model_validator(mode="after")
    def password_is_not_the_email(self) -> RegisterRequest:
        if self.password.lower() == self.email.lower():
            raise ValueError("choose a password different from your email")
        return self


class LoginRequest(Strict):
    email: str
    password: str = Field(min_length=1, max_length=128)


class ProfileRequest(Strict):
    full_name: str
    birth_date: date
    cin: str
    phone: str

    _name = field_validator("full_name")(valid_name)
    _phone = field_validator("phone")(valid_phone)

    @field_validator("cin")
    @classmethod
    def check_cin(cls, value: str) -> str:
        if not _CIN.match(value.replace(" ", "")):
            raise ValueError("a national ID looks like AB123456")
        return value.replace(" ", "").upper()


class UserOut(BaseModel):
    id: str
    email: str
    full_name: str
    phone: str | None
    birth_date: date | None
    cin_hint: str | None


# ------------------------------------------------------------- applications ----


class PersonalInfo(ProfileRequest):
    email: str

    _email = field_validator("email")(valid_email)


class FinancialInfo(Strict):
    marital_status: Literal[*MARITAL_STATUSES]  # type: ignore[valid-type]
    dependents: int = Field(ge=0, le=10)
    employment_status: Literal[*EMPLOYMENT_STATUSES]  # type: ignore[valid-type]
    job_title: str = Field(min_length=2, max_length=80)
    employer_name: str = Field(min_length=2, max_length=80)
    employment_years: float = Field(ge=0, le=60)
    monthly_income: int = Field(ge=1, le=MAX_INCOME)
    additional_income: int = Field(default=0, ge=0, le=MAX_INCOME)


class LoanInfo(Strict):
    purpose: Literal[*LOAN_PURPOSES]  # type: ignore[valid-type]
    amount: int = Field(ge=MIN_AMOUNT, le=MAX_AMOUNT)
    term_months: Literal[*TERMS]  # type: ignore[valid-type]


class ApplicationCreate(Strict):
    client_request_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    personal: PersonalInfo
    financial: FinancialInfo
    loan: LoanInfo

    @model_validator(mode="after")
    def adult_and_born(self) -> ApplicationCreate:
        today = date.today()
        born = self.personal.birth_date
        if born >= today:
            raise ValueError("date of birth must be in the past")
        age = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
        if age < 18:
            raise ValueError("you must be at least 18 to apply")
        if age > 100:
            raise ValueError("check the date of birth")
        return self


class ReasonOut(BaseModel):
    code: str
    title: str
    advice: str


class ApplicantOut(BaseModel):
    full_name: str
    birth_date: date
    phone: str
    email: str
    cin_hint: str
    marital_status: str
    dependents: int
    employment_status: str
    job_title: str
    employer_name: str
    employment_years: float
    monthly_income: int
    additional_income: int


ApplicationStatus = Literal["approved", "declined", "in_review", "accepted", "expired"]


class ApplicationOut(BaseModel):
    id: str
    reference: str
    created_at: datetime
    status: ApplicationStatus
    purpose: str
    amount_cents: int
    term_months: int
    rate_bp: int | None
    monthly_payment_cents: int | None
    total_repayable_cents: int | None
    reasons: list[ReasonOut]
    next_steps: list[str]
    max_affordable_amount: int | None
    decided_at: datetime | None
    offer_expires_at: datetime | None
    loan_id: str | None
    applicant: ApplicantOut | None = None
    disclaimer: str


class AcceptRequest(Strict):
    signature_name: str = Field(min_length=3, max_length=120)
    agree: Literal[True]
    payment_day: int = Field(default=15, ge=1, le=28)


# -------------------------------------------------------------------- loans ----


class InstallmentOut(BaseModel):
    number: int
    due_date: date
    amount_cents: int
    principal_cents: int
    interest_cents: int
    balance_after_cents: int
    paid_at: datetime | None
    status: Literal["paid", "overdue", "upcoming"]
    payable: bool


class LoanOut(BaseModel):
    id: str
    application_id: str
    purpose: str
    status: Literal["active", "closed"]
    principal_cents: int
    term_months: int
    rate_bp: int
    monthly_payment_cents: int
    payment_day: int
    start_date: date
    signed_at: datetime
    repaid_cents: int
    repaid_installments: int
    remaining_cents: int
    remaining_installments: int
    next_due_date: date | None
    next_installment_number: int | None
    installments: list[InstallmentOut]
    disclaimer: str


class PayRequest(Strict):
    installment_number: int = Field(ge=1)


class PaymentDayRequest(Strict):
    day: int = Field(ge=1, le=28)


class QuoteOut(BaseModel):
    amount: int
    term_months: int
    annual_rate_bp: int
    monthly_payment_cents: int
    total_repayable_cents: int
    total_interest_cents: int
    note: str


class NotificationOut(BaseModel):
    id: str
    kind: Literal["decision", "payment_due", "payment_overdue", "review"]
    title: str
    body: str
    at: datetime
    link: str


class ResolveRequest(Strict):
    decision: Literal["approve", "decline"]
    reviewer: str = Field(min_length=2, max_length=120)
    note: str = Field(min_length=3, max_length=1000)
