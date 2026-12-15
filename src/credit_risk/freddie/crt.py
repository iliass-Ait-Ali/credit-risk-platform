"""CRT file naming, the inferred column table, and delinquency helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Literal

N_COLUMNS = 90

#: Three layouts share the ``*_lld.txt`` name. 953 files are 90-column pipe-delimited rows
#: (``main``). The 11 SC*/SPI* deals differ: the six SC deals use 800-byte CRLF records
#: tagged 10 header / 20 loan / 50 performance / 80 trailer, and the five SPI deals use 118
#: delimited columns in a different order. Only ``main`` is parsed.
LEGACY_RECORD_BYTES = 800
LEGACY_DEAL_PATTERN = r"(SC|SPI)\d"

FileKind = Literal["lld", "lld_eu", "agg_zipcode"]
Confidence = Literal["HIGH", "MEDIUM", "LOW", "UNKNOWN", "EMPTY"]

_FILENAME = re.compile(
    r"^(?P<deal>[0-9A-Za-z]+?)_(?P<release>\d{8})_(?P<kind>lld_eu|lld|agg_zipcode)\.txt$"
)

#: Cells with fewer loans than this are suppressed from every published aggregate, so a
#: breakdown cannot isolate a handful of borrowers.
MIN_CELL = 100


@dataclass(frozen=True)
class CrtFile:
    name: str
    deal: str
    release: date
    kind: FileKind


def parse_filename(name: str) -> CrtFile:
    """``22DNA4_20250601_lld.txt`` -> deal ``22DNA4``, release 2025-06-01, kind ``lld``.

    Raises ``ValueError`` for anything else: an unexpected file in the folder is a
    finding, not something to skip silently.
    """
    match = _FILENAME.match(name)
    if match is None:
        raise ValueError(f"unrecognised CRT file name: {name!r}")
    stamp = match["release"]
    return CrtFile(
        name=name,
        deal=match["deal"],
        release=date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:])),
        kind=match["kind"],  # type: ignore[arg-type]
    )


@dataclass(frozen=True)
class ColumnSpec:
    index: int  # 1-based position in the file
    name: str
    meaning: str
    confidence: Confidence
    evidence: str

    @property
    def key(self) -> str:
        return f"c{self.index:02d}"


def _c(index: int, name: str, meaning: str, confidence: Confidence, evidence: str) -> ColumnSpec:
    return ColumnSpec(index, name, meaning, confidence, evidence)


#: Inferred from value patterns only. HIGH = unambiguous value domain or confirmed by a
#: cross-check in the profiler; MEDIUM = strongly suggested but not independently
#: confirmed; LOW/UNKNOWN = do not use.
COLUMNS: tuple[ColumnSpec, ...] = (
    _c(
        1,
        "reporting_period",
        "reporting month (YYYYMM)",
        "HIGH",
        "equals the release month in the file name",
    ),
    _c(2, "deal_name", "CRT deal identifier", "HIGH", "equals the file-name prefix"),
    _c(
        3,
        "loan_id",
        "loan identifier, unique within a deal and period",
        "HIGH",
        "uniqueness checked",
    ),
    _c(4, "loan_type", "FRM (fixed-rate) only in this release", "HIGH", "single value FRM"),
    _c(
        5, "seller_name", "seller (small sellers pooled as OTHER)", "MEDIUM", "65 names incl. OTHER"
    ),
    _c(6, "property_state", "US state / territory", "HIGH", "54 valid 2-letter codes"),
    _c(7, "zip3", "3-digit ZIP prefix", "HIGH", "3 digits, ~888 values"),
    _c(
        8,
        "msa_code",
        "metropolitan area code (blank outside an MSA)",
        "MEDIUM",
        "5-digit codes, ~91% present",
    ),
    _c(9, "first_payment_date", "first payment month (YYYYMM)", "HIGH", "loan age agrees with it"),
    _c(10, "maturity_date", "scheduled maturity month (YYYYMM)", "HIGH", "= first payment + term"),
    _c(
        11,
        "original_term_months",
        "original loan term in months",
        "HIGH",
        "360 dominant, 120-480 range",
    ),
    _c(12, "original_interest_rate", "note rate at origination (%)", "HIGH", "1.99-8.625"),
    _c(
        13,
        "original_upb",
        "original unpaid principal balance ($)",
        "HIGH",
        "rounded to $1,000; 417,000 conforming limit visible",
    ),
    _c(
        14,
        "upb_at_issuance",
        "balance when the deal was issued ($)",
        "MEDIUM",
        "<= original UPB; equals current UPB in a new deal",
    ),
    _c(
        15,
        "loan_purpose",
        "P purchase / N no-cash-out refinance / C cash-out refinance",
        "MEDIUM",
        "3-value domain, P dominant",
    ),
    _c(16, "channel", "B broker / C correspondent / R retail", "MEDIUM", "3-value domain"),
    _c(17, "property_type", "SF, PU, CO, MH, CP", "HIGH", "standard property-type domain"),
    _c(18, "number_of_units", "1-4", "HIGH", "1-4"),
    _c(
        19, "occupancy_status", "P principal / I investor / S second home", "HIGH", "3-value domain"
    ),
    _c(20, "number_of_borrowers", "1-5", "HIGH", "1-5"),
    _c(21, "first_time_homebuyer", "Y / N / 9 unknown", "MEDIUM", "Y,N plus one 9"),
    _c(22, "col_22", "constant N; meaning unknown", "UNKNOWN", "single value"),
    _c(
        23,
        "credit_score_origination",
        "credit score at origination (9999 = unavailable)",
        "HIGH",
        "600-850 plus 9999",
    ),
    _c(24, "original_ltv", "original loan-to-value (%)", "HIGH", "61-97"),
    _c(25, "original_cltv", "original combined LTV (%)", "HIGH", ">= original LTV"),
    _c(26, "original_dti", "debt-to-income (%), 999 = unavailable", "HIGH", "1-65 plus 999"),
    _c(
        27,
        "mortgage_insurance_pct",
        "mortgage-insurance coverage (%)",
        "MEDIUM",
        "0/12/25/30/35, 999 unknown",
    ),
    _c(28, "col_28", "constant 9999; meaning unknown", "UNKNOWN", "single value"),
    _c(
        29,
        "special_program",
        "F / H, present for ~10% of loans; meaning unverified",
        "LOW",
        "2-value domain",
    ),
    _c(30, "col_30", "coded 1/2/3/7; meaning unverified", "LOW", "4-value domain"),
    _c(31, "empty_31", "always empty", "EMPTY", "0% populated"),
    _c(32, "empty_32", "always empty", "EMPTY", "0% populated"),
    _c(
        33,
        "servicer_name",
        "servicer (small servicers pooled as OTHER)",
        "MEDIUM",
        "61 names incl. OTHER",
    ),
    _c(
        34,
        "loan_age",
        "months since first payment (frozen once the loan terminates)",
        "HIGH",
        "equals months since first payment for 97.6% of active loans; +1 per month",
    ),
    _c(
        35,
        "remaining_months_legal",
        "remaining months to legal maturity (frozen once terminated)",
        "HIGH",
        "= maturity - period + 1 for every active loan",
    ),
    _c(
        36,
        "remaining_months",
        "remaining months to scheduled maturity (re-amortised)",
        "MEDIUM",
        "differs from the legal figure for ~63% of active loans",
    ),
    _c(
        37,
        "delinquency_status",
        "00 current, 01..n months delinquent, RA = REO acquisition",
        "HIGH",
        "equals the last code of the history for 99.98% of rows",
    ),
    _c(
        38,
        "payment_history_24m",
        "24 two-character status codes, oldest first, newest LAST; XX = unknown",
        "HIGH",
        "shifts by exactly one code between consecutive months for 100% of active pairs",
    ),
    _c(
        39,
        "current_interest_rate",
        "current note rate (%)",
        "HIGH",
        "equals original rate for fixed-rate loans",
    ),
    _c(
        40,
        "current_upb",
        "current actual unpaid principal balance ($)",
        "HIGH",
        "positive for every active loan, zero for every terminated one; rises for only 139 rows",
    ),
    _c(
        41,
        "col_41",
        "tracks current UPB; meaning unverified",
        "LOW",
        "equals col 40 almost everywhere",
    ),
    _c(
        42,
        "upb_at_removal",
        "balance when the loan left the pool ($)",
        "MEDIUM",
        "non-zero only where a zero-balance code is set",
    ),
    _c(
        43,
        "zero_balance_code",
        "why the loan left the pool: 01, 99, 03, 09, 96 or 98 (code meanings unverified)",
        "MEDIUM",
        "set => balance 0; once set the whole record is frozen in every later release",
    ),
    _c(
        44,
        "zero_balance_date",
        "month the loan left the pool (YYYYMM)",
        "MEDIUM",
        "populated exactly when the code is",
    ),
    _c(
        48,
        "last_paid_installment_date",
        "month of the last paid instalment (YYYYMM)",
        "MEDIUM",
        "~one month before the reporting period",
    ),
    _c(59, "col_59", "N / 7 / Y; meaning unverified", "LOW", "3-value domain"),
    _c(
        62,
        "credit_score_issuance",
        "credit score at deal issuance (9999 = unavailable)",
        "MEDIUM",
        "same distribution as column 23",
    ),
    _c(
        63,
        "credit_score_current",
        "current credit score (9999 = unavailable)",
        "MEDIUM",
        "9999 for about half of rows",
    ),
    _c(90, "col_90", "mostly 9, with 1/2/3; meaning unverified", "LOW", "4-value domain"),
)

#: Columns whose meaning I could not even guess, listed so the profile shows the gap.
_NAMED = {spec.index for spec in COLUMNS}
COLUMNS = COLUMNS + tuple(
    _c(
        i,
        f"col_{i:02d}",
        "meaning unknown (see profile for its value domain)",
        "UNKNOWN",
        "not inferred",
    )
    for i in range(1, N_COLUMNS + 1)
    if i not in _NAMED
)
COLUMNS = tuple(sorted(COLUMNS, key=lambda spec: spec.index))
assert [spec.index for spec in COLUMNS] == list(range(1, N_COLUMNS + 1))


def status_to_months(code: str | None) -> int | None:
    """Delinquency status -> months delinquent. ``RA`` (REO) counts as a terminal 90+ state.

    Returns ``None`` for an unknown status (``X``, blank or unparsable).
    """
    if code is None:
        return None
    text = code.strip().upper()
    if text == "RA":
        return 99
    if text.isdigit():
        return int(text)
    return None


def is_serious_delinquency(code: str | None) -> bool:
    """90+ days past due: status of three or more months, or REO acquisition."""
    months = status_to_months(code)
    return months is not None and months >= 3


def history_codes(history: str) -> list[str]:
    """Split the 48-character field into its 24 two-character monthly codes (oldest first)."""
    if len(history) % 2:
        raise ValueError(f"history length must be even, got {len(history)}")
    return [history[i : i + 2] for i in range(0, len(history), 2)]


def history_shift_consistent(older: str, newer: str) -> bool:
    """Do two consecutive-month histories line up by exactly one code (newest last)?

    This is how the profiler established that the newest month is the *last* code: for
    active loans, last month's string minus its oldest code equals this month's string
    minus its newest. It does not hold for terminated loans, whose records are frozen.
    """
    if len(older) != len(newer) or len(older) % 2:
        return False
    return older[2:] == newer[:-2]


def legacy_file(deal: str) -> bool:
    """True for the SC*/SPI* deals, whose files use a layout other than the main 90 columns."""
    return re.search(LEGACY_DEAL_PATTERN, deal) is not None
