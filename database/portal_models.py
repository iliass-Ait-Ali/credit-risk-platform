"""CrediFlow customer-portal schema: accounts, applications, loans, instalments.

Separate from ``models.py`` on purpose. That module is the *platform audit trail*
and, by design, retains no applicant data - only identifiers and payload digests.
A customer portal cannot work that way: it has to remember who someone is and
what they applied for. This module holds exactly that and nothing more.

Data-minimisation choices made here:

- **no CIN / national ID is stored**, only a masked hint (``cin_hint``) so the
  customer can recognise it; nothing in the demo needs the full number;
- **passwords are stored as salted scrypt hashes**, session tokens as SHA-256
  digests, so a copy of this database cannot be replayed as a login;
- **money is integer centimes**, never a float.

Every row describes a *simulated* product. No funds exist, move or are owed.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any, overload

from sqlalchemy import (
    JSON,
    BigInteger,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.models import Base, _now, _uuid


@overload
def as_utc(value: datetime) -> datetime: ...


@overload
def as_utc(value: None) -> None: ...


def as_utc(value: datetime | None) -> datetime | None:
    """SQLite returns naive datetimes; everything stored here is UTC."""
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


class PortalUser(Base):
    __tablename__ = "portal_users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    email: Mapped[str] = mapped_column(String(254), nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(String(300), nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    phone: Mapped[str | None] = mapped_column(String(32))
    birth_date: Mapped[date | None] = mapped_column(Date)
    cin_hint: Mapped[str | None] = mapped_column(String(12))
    failed_logins: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    applications: Mapped[list[LoanApplication]] = relationship(back_populates="user")


class PortalSession(Base):
    """Server-side session; ``id`` is the SHA-256 of the cookie token."""

    __tablename__ = "portal_sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("portal_users.id"), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    __table_args__ = (Index("ix_portal_session_user", "user_id"),)


class LoanApplication(Base):
    __tablename__ = "loan_applications"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("portal_users.id"), nullable=False)
    #: client-generated; makes a double-clicked "Submit" idempotent per user
    client_request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    # -- what the customer submitted ------------------------------------------
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    birth_date: Mapped[date] = mapped_column(Date, nullable=False)
    phone: Mapped[str] = mapped_column(String(32), nullable=False)
    email: Mapped[str] = mapped_column(String(254), nullable=False)
    cin_hint: Mapped[str] = mapped_column(String(12), nullable=False)
    marital_status: Mapped[str] = mapped_column(String(20), nullable=False)
    dependents: Mapped[int] = mapped_column(Integer, nullable=False)
    employment_status: Mapped[str] = mapped_column(String(40), nullable=False)
    job_title: Mapped[str] = mapped_column(String(120), nullable=False)
    employer_name: Mapped[str] = mapped_column(String(120), nullable=False)
    employment_years: Mapped[float] = mapped_column(Float, nullable=False)
    monthly_income_cents: Mapped[int] = mapped_column(BigInteger, nullable=False)
    additional_income_cents: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    purpose: Mapped[str] = mapped_column(String(40), nullable=False)
    amount_cents: Mapped[int] = mapped_column(BigInteger, nullable=False)
    term_months: Mapped[int] = mapped_column(Integer, nullable=False)

    # -- the decision -----------------------------------------------------------
    #: approved | declined | in_review | accepted (offer signed, loan exists)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    rate_bp: Mapped[int | None] = mapped_column(Integer)  # annual rate in basis points
    monthly_payment_cents: Mapped[int | None] = mapped_column(BigInteger)
    reasons: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    next_steps: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    max_affordable_amount: Mapped[int | None] = mapped_column(Integer)
    payment_to_income: Mapped[float | None] = mapped_column(Float)
    risk_probability: Mapped[float | None] = mapped_column(Float)
    risk_band: Mapped[str | None] = mapped_column(String(20))
    model_version: Mapped[str | None] = mapped_column(String(64))
    lending_policy_version: Mapped[str] = mapped_column(String(40), nullable=False)
    model_policy_version: Mapped[str | None] = mapped_column(String(64))
    prediction_event_id: Mapped[str | None] = mapped_column(String(36))
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    offer_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    resolved_by: Mapped[str | None] = mapped_column(String(120))
    resolution_note: Mapped[str | None] = mapped_column(Text)

    user: Mapped[PortalUser] = relationship(back_populates="applications")
    loan: Mapped[Loan | None] = relationship(back_populates="application", uselist=False)

    __table_args__ = (
        UniqueConstraint("user_id", "client_request_id", name="uq_application_request"),
        Index("ix_application_user_created", "user_id", "created_at"),
        Index("ix_application_status", "status"),
    )


class Loan(Base):
    """A signed offer. ``disbursed`` is a label: no money moves in this demonstration."""

    __tablename__ = "loans"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    application_id: Mapped[str] = mapped_column(
        ForeignKey("loan_applications.id"), nullable=False, unique=True
    )
    user_id: Mapped[str] = mapped_column(ForeignKey("portal_users.id"), nullable=False)
    principal_cents: Mapped[int] = mapped_column(BigInteger, nullable=False)
    term_months: Mapped[int] = mapped_column(Integer, nullable=False)
    rate_bp: Mapped[int] = mapped_column(Integer, nullable=False)
    monthly_payment_cents: Mapped[int] = mapped_column(BigInteger, nullable=False)
    payment_day: Mapped[int] = mapped_column(Integer, nullable=False)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    signed_name: Mapped[str] = mapped_column(String(120), nullable=False)
    signed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    application: Mapped[LoanApplication] = relationship(back_populates="loan")
    installments: Mapped[list[LoanInstallment]] = relationship(
        back_populates="loan", order_by="LoanInstallment.number", cascade="all, delete-orphan"
    )

    __table_args__ = (Index("ix_loan_user", "user_id"),)


class LoanInstallment(Base):
    __tablename__ = "loan_installments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    loan_id: Mapped[str] = mapped_column(ForeignKey("loans.id"), nullable=False)
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    due_date: Mapped[date] = mapped_column(Date, nullable=False)
    amount_cents: Mapped[int] = mapped_column(BigInteger, nullable=False)
    principal_cents: Mapped[int] = mapped_column(BigInteger, nullable=False)
    interest_cents: Mapped[int] = mapped_column(BigInteger, nullable=False)
    balance_after_cents: Mapped[int] = mapped_column(BigInteger, nullable=False)
    paid_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    loan: Mapped[Loan] = relationship(back_populates="installments")

    __table_args__ = (UniqueConstraint("loan_id", "number", name="uq_installment_number"),)
