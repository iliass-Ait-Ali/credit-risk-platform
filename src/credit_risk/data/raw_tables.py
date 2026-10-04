"""Declarative description of the eight raw Home Credit tables.

This is the single source of truth for table grain, keys and relationships. The
bronze builder, the data contracts (Phase 3) and the silver aggregates (Phase
2.2) all read it, so a key can never be assumed differently in two places.

Grain and key claims here are *asserted*, not trusted: ``scripts/build_bronze.py``
verifies every one of them against the data and records the result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

APPLICANT_KEY = "SK_ID_CURR"
BUREAU_KEY = "SK_ID_BUREAU"
PREVIOUS_KEY = "SK_ID_PREV"


@dataclass(frozen=True)
class RawTableSpec:
    """Structure of one raw Kaggle table."""

    name: str
    grain: str
    primary_key: tuple[str, ...]
    foreign_keys: dict[str, str] = field(default_factory=dict)
    has_target: bool = False
    notes: str = ""

    @property
    def is_applicant_level(self) -> bool:
        return self.primary_key == (APPLICANT_KEY,)


RAW_TABLES: dict[str, RawTableSpec] = {
    "application_train": RawTableSpec(
        name="application_train",
        grain="one row per loan application (the modelling population)",
        primary_key=(APPLICANT_KEY,),
        has_target=True,
        notes="122 columns including TARGET; DAYS_EMPLOYED uses sentinel 365243",
    ),
    "application_test": RawTableSpec(
        name="application_test",
        grain="one row per scoring application (Kaggle submission set, unlabelled)",
        primary_key=(APPLICANT_KEY,),
        notes="no TARGET column; unused by V0",
    ),
    "bureau": RawTableSpec(
        name="bureau",
        grain="one row per credit reported to the credit bureau",
        primary_key=(BUREAU_KEY,),
        foreign_keys={APPLICANT_KEY: "application_train"},
        notes="credits from other institutions, reported before the application",
    ),
    "bureau_balance": RawTableSpec(
        name="bureau_balance",
        grain="one row per bureau credit per month",
        primary_key=(BUREAU_KEY, "MONTHS_BALANCE"),
        foreign_keys={BUREAU_KEY: "bureau"},
        notes="joins to the applicant only through bureau; STATUS carries DPD buckets",
    ),
    "previous_application": RawTableSpec(
        name="previous_application",
        grain="one row per previous Home Credit application",
        primary_key=(PREVIOUS_KEY,),
        foreign_keys={APPLICANT_KEY: "application_train"},
    ),
    "POS_CASH_balance": RawTableSpec(
        name="POS_CASH_balance",
        grain="one row per previous POS/cash loan per month",
        primary_key=(PREVIOUS_KEY, "MONTHS_BALANCE"),
        foreign_keys={
            PREVIOUS_KEY: "previous_application",
            APPLICANT_KEY: "application_train",
        },
    ),
    "credit_card_balance": RawTableSpec(
        name="credit_card_balance",
        grain="one row per previous credit card per month",
        primary_key=(PREVIOUS_KEY, "MONTHS_BALANCE"),
        foreign_keys={
            PREVIOUS_KEY: "previous_application",
            APPLICANT_KEY: "application_train",
        },
    ),
    "installments_payments": RawTableSpec(
        name="installments_payments",
        grain="one row per instalment payment event",
        primary_key=(),
        foreign_keys={
            PREVIOUS_KEY: "previous_application",
            APPLICANT_KEY: "application_train",
        },
        notes=(
            "no natural primary key: an instalment can be re-versioned "
            "(NUM_INSTALMENT_VERSION) and paid in several transactions"
        ),
    ),
}

#: Tables that carry applicant history and feed the silver aggregates.
HISTORY_TABLES: tuple[str, ...] = (
    "bureau",
    "bureau_balance",
    "previous_application",
    "POS_CASH_balance",
    "credit_card_balance",
    "installments_payments",
)

#: Sentinel values that must never be treated as measurements.
SENTINELS: dict[str, dict[str, float]] = {
    "application_train": {"DAYS_EMPLOYED": 365243},
    "application_test": {"DAYS_EMPLOYED": 365243},
    "previous_application": {
        "DAYS_FIRST_DRAWING": 365243,
        "DAYS_FIRST_DUE": 365243,
        "DAYS_LAST_DUE_1ST_VERSION": 365243,
        "DAYS_LAST_DUE": 365243,
        "DAYS_TERMINATION": 365243,
    },
}
