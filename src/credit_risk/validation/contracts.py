"""Declarative data contracts.

A contract states what must be true of a table. The runner turns each statement
into a query and reports PASS/FAIL with the offending count — so an invariant
breach *fails*, rather than printing a diagnostic nobody reads (which is what V0
did in its notebooks).

Contracts are data, not code paths: the same objects drive the validation
script, the pytest suite and the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

ColumnKind = Literal["integer", "numeric", "binary", "categorical"]


@dataclass(frozen=True)
class ColumnContract:
    """What must hold for one column."""

    name: str
    kind: ColumnKind
    required: bool = True
    nullable: bool = True
    minimum: float | None = None
    maximum: float | None = None
    allowed: tuple[str, ...] | None = None
    unique: bool = False
    max_null_share: float | None = None
    note: str = ""


@dataclass(frozen=True)
class TableContract:
    """What must hold for one table."""

    name: str
    primary_key: tuple[str, ...]
    columns: tuple[ColumnContract, ...]
    expected_rows: int | None = None
    expected_columns: int | None = None
    forbidden_columns: tuple[str, ...] = ()
    finite_columns: tuple[str, ...] = ()
    column_order: tuple[str, ...] = ()
    notes: str = ""
    extras: dict[str, str] = field(default_factory=dict)

    def column(self, name: str) -> ColumnContract | None:
        for contract in self.columns:
            if contract.name == name:
                return contract
        return None


# --------------------------------------------------------------------------
# Shared column contracts
# --------------------------------------------------------------------------

APPLICANT_KEY = ColumnContract(
    name="SK_ID_CURR",
    kind="integer",
    nullable=False,
    unique=True,
    minimum=100000,
    note="Kaggle applicant identifier; must be unique and never null",
)

TARGET = ColumnContract(
    name="TARGET",
    kind="binary",
    nullable=False,
    minimum=0,
    maximum=1,
    note="1 = payment difficulty on an early instalment; NOT a Basel default",
)

#: Categories the model may legitimately see. An unseen category at scoring time
#: is a contract breach, not something to silently encode as a new integer.
GENDER_VALUES = ("M", "F", "XNA")
CONTRACT_TYPES = ("Cash loans", "Revolving loans")
EDUCATION_VALUES = (
    "Secondary / secondary special",
    "Higher education",
    "Incomplete higher",
    "Lower secondary",
    "Academic degree",
)
FAMILY_STATUS_VALUES = (
    "Married",
    "Single / not married",
    "Civil marriage",
    "Separated",
    "Widow",
    "Unknown",
)


APPLICATION_COLUMNS: tuple[ColumnContract, ...] = (
    APPLICANT_KEY,
    TARGET,
    ColumnContract(
        name="CODE_GENDER",
        kind="categorical",
        nullable=False,
        allowed=GENDER_VALUES,
        note="'XNA' occurs 4 times and is a genuine data-quality artefact",
    ),
    ColumnContract(
        name="NAME_CONTRACT_TYPE",
        kind="categorical",
        nullable=False,
        allowed=CONTRACT_TYPES,
    ),
    ColumnContract(
        name="NAME_EDUCATION_TYPE",
        kind="categorical",
        nullable=False,
        allowed=EDUCATION_VALUES,
    ),
    ColumnContract(
        name="NAME_FAMILY_STATUS",
        kind="categorical",
        nullable=False,
        allowed=FAMILY_STATUS_VALUES,
    ),
    ColumnContract(
        name="AMT_INCOME_TOTAL",
        kind="numeric",
        nullable=False,
        minimum=0,
        note="income cannot be negative; zero would be a data error",
    ),
    ColumnContract(name="AMT_CREDIT", kind="numeric", nullable=False, minimum=0),
    ColumnContract(name="AMT_ANNUITY", kind="numeric", minimum=0, max_null_share=0.001),
    ColumnContract(name="AMT_GOODS_PRICE", kind="numeric", minimum=0, max_null_share=0.01),
    ColumnContract(
        name="DAYS_BIRTH",
        kind="integer",
        nullable=False,
        maximum=0,
        note="relative day offset: must never be positive",
    ),
    ColumnContract(
        name="DAYS_REGISTRATION",
        kind="numeric",
        maximum=0,
        note="relative day offset: must never be positive",
    ),
    ColumnContract(
        name="DAYS_ID_PUBLISH",
        kind="integer",
        maximum=0,
        note="relative day offset: must never be positive",
    ),
    ColumnContract(name="CNT_CHILDREN", kind="integer", nullable=False, minimum=0),
    ColumnContract(name="CNT_FAM_MEMBERS", kind="numeric", minimum=0),
    ColumnContract(name="EXT_SOURCE_1", kind="numeric", minimum=0, maximum=1),
    ColumnContract(name="EXT_SOURCE_2", kind="numeric", minimum=0, maximum=1),
    ColumnContract(name="EXT_SOURCE_3", kind="numeric", minimum=0, maximum=1),
)


DERIVED_COLUMNS: tuple[ColumnContract, ...] = (
    ColumnContract(
        name="FLAG_DAYS_EMPLOYED_ANOMALY",
        kind="binary",
        nullable=False,
        minimum=0,
        maximum=1,
    ),
    ColumnContract(
        name="AGE_YEARS",
        kind="numeric",
        nullable=False,
        minimum=18,
        maximum=100,
        note="a credit applicant outside 18-100 would be a data error",
    ),
    ColumnContract(
        name="EMPLOYED_YEARS",
        kind="numeric",
        minimum=0,
        maximum=100,
        note="NULL when the not-employed sentinel is set; never 1000 years",
    ),
    ColumnContract(name="EXT_SOURCE_MEAN", kind="numeric", minimum=0, maximum=1),
    ColumnContract(name="EXT_SOURCE_MIN", kind="numeric", minimum=0, maximum=1),
    ColumnContract(name="EXT_SOURCE_MAX", kind="numeric", minimum=0, maximum=1),
    ColumnContract(
        name="EXT_SOURCE_COUNT",
        kind="integer",
        nullable=False,
        minimum=0,
        maximum=3,
    ),
    ColumnContract(
        name="CREDIT_INCOME_RATIO", kind="numeric", minimum=0, max_null_share=0.001
    ),
    ColumnContract(name="ANNUITY_INCOME_RATIO", kind="numeric", minimum=0),
    ColumnContract(name="CREDIT_TERM", kind="numeric", minimum=0, maximum=1),
    ColumnContract(name="CHILDREN_RATIO", kind="numeric", minimum=0, maximum=1),
    ColumnContract(name="DOCUMENT_COUNT", kind="integer", nullable=False, minimum=0, maximum=20),
    ColumnContract(name="CONTACT_COUNT", kind="integer", nullable=False, minimum=0, maximum=6),
    ColumnContract(
        name="REGION_MISMATCH_COUNT", kind="integer", nullable=False, minimum=0, maximum=6
    ),
)


HISTORY_COLUMNS: tuple[ColumnContract, ...] = (
    ColumnContract(name="BUREAU_COUNT", kind="integer", minimum=1),
    ColumnContract(name="BUREAU_ACTIVE_RATIO", kind="numeric", minimum=0, maximum=1),
    ColumnContract(name="BUREAU_DAYS_CREDIT_MAX", kind="integer", maximum=0),
    ColumnContract(name="BB_DPD_RATIO", kind="numeric", minimum=0, maximum=1),
    ColumnContract(name="BB_WORST_STATUS", kind="integer", minimum=0, maximum=5),
    ColumnContract(name="PREV_COUNT", kind="integer", minimum=1),
    ColumnContract(name="PREV_APPROVAL_RATE", kind="numeric", minimum=0, maximum=1),
    ColumnContract(name="PREV_REFUSAL_RATE", kind="numeric", minimum=0, maximum=1),
    ColumnContract(name="PREV_DAYS_DECISION_MAX", kind="integer", maximum=-1),
    ColumnContract(name="INST_COUNT", kind="integer", minimum=1),
    ColumnContract(name="INST_LATE_RATIO", kind="numeric", minimum=0, maximum=1),
    ColumnContract(name="INST_DPD_MEAN", kind="numeric", minimum=0),
    ColumnContract(
        name="CC_UTILISATION_MEAN",
        kind="numeric",
        maximum=50,
        note=(
            "deliberately has NO lower bound of zero. The first draft of this "
            "contract asserted >= 0 and failed on 28 applicants: 2,345 card-months "
            "carry a negative AMT_BALANCE (down to -420,250), i.e. the customer "
            "overpaid and the lender owes them. Negative utilisation is a real "
            "state, so the contract was corrected rather than the data"
        ),
    ),
    ColumnContract(name="POS_DPD_RATIO", kind="numeric", minimum=0, maximum=1),
)


HISTORY_INDICATORS: tuple[ColumnContract, ...] = tuple(
    ColumnContract(name=name, kind="binary", nullable=False, minimum=0, maximum=1)
    for name in (
        "HAS_BUREAU_HISTORY",
        "HAS_BUREAU_BALANCE_HISTORY",
        "HAS_PREVIOUS_APPLICATION_HISTORY",
        "HAS_INSTALLMENTS_PAYMENTS_HISTORY",
        "HAS_CREDIT_CARD_BALANCE_HISTORY",
        "HAS_POS_CASH_BALANCE_HISTORY",
    )
)


#: Columns that must never appear in a feature matrix. `SK_ID_CURR` is an
#: identifier, and the dropped-on-availability features must not sneak back in.
FORBIDDEN_IN_FEATURES: tuple[str, ...] = (
    "TARGET",
    "SK_ID_CURR",
    "BUREAU_DAYS_CREDIT_UPDATE_MAX",
)


GOLD_CONTRACT = TableContract(
    name="gold.application_features",
    primary_key=("SK_ID_CURR",),
    columns=APPLICATION_COLUMNS + DERIVED_COLUMNS + HISTORY_COLUMNS + HISTORY_INDICATORS,
    expected_rows=307_511,
    expected_columns=235,
    forbidden_columns=("BUREAU_DAYS_CREDIT_UPDATE_MAX",),
    finite_columns=(
        "CREDIT_INCOME_RATIO",
        "ANNUITY_INCOME_RATIO",
        "CREDIT_TERM",
        "CREDIT_GOODS_RATIO",
        "DOWN_PAYMENT_RATIO",
        "INCOME_PER_PERSON",
        "CREDIT_PER_PERSON",
        "CHILDREN_RATIO",
        "EMPLOYED_LIFE_RATIO",
        "BUREAU_DEBT_CREDIT_RATIO",
        "CC_UTILISATION_MEAN",
        "CC_UTILISATION_MAX",
        "INST_PAYMENT_RATIO_MEAN",
    ),
    notes="the labelled modelling table produced by scripts/build_gold.py",
)


SCORING_CONTRACT = TableContract(
    name="gold.application_scoring",
    primary_key=("SK_ID_CURR",),
    columns=tuple(c for c in GOLD_CONTRACT.columns if c.name != "TARGET"),
    expected_rows=48_744,
    expected_columns=234,
    forbidden_columns=("TARGET", "BUREAU_DAYS_CREDIT_UPDATE_MAX"),
    finite_columns=GOLD_CONTRACT.finite_columns,
    notes="the unlabelled scoring table; must carry no TARGET at all",
)


CONTRACTS: dict[str, TableContract] = {
    "application_features": GOLD_CONTRACT,
    "application_scoring": SCORING_CONTRACT,
}
