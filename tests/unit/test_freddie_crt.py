"""Freddie Mac CRT helpers: names, status codes, history strings, the column table."""

from __future__ import annotations

from datetime import date

import pytest
from credit_risk.freddie.crt import (
    COLUMNS,
    N_COLUMNS,
    history_codes,
    history_shift_consistent,
    is_serious_delinquency,
    legacy_file,
    parse_filename,
    status_to_months,
)


def test_parse_filename_extracts_deal_release_and_kind():
    f = parse_filename("22DNA4_20250601_lld.txt")
    assert (f.deal, f.release, f.kind) == ("22DNA4", date(2025, 6, 1), "lld")
    assert parse_filename("26DNA1_20260101_lld_eu.txt").kind == "lld_eu"
    assert parse_filename("26DNA1_20260101_agg_zipcode.txt").kind == "agg_zipcode"


@pytest.mark.parametrize(
    "bad", ["readme.txt", "22DNA4_2025_lld.txt", "22DNA4_20250601_lld.csv", "22DNA4_20250601.txt"]
)
def test_unexpected_files_are_an_error_not_a_skip(bad):
    with pytest.raises(ValueError):
        parse_filename(bad)


@pytest.mark.parametrize(
    ("code", "months"),
    [
        ("00", 0),
        ("01", 1),
        ("03", 3),
        ("12", 12),
        ("RA", 99),
        ("ra", 99),
        (" 02 ", 2),
        ("XX", None),
        ("", None),
        (None, None),
    ],
)
def test_status_to_months(code, months):
    assert status_to_months(code) == months


def test_serious_delinquency_is_90_plus_or_reo():
    assert [
        is_serious_delinquency(c) for c in ("00", "01", "02", "03", "09", "RA", "XX", None)
    ] == [
        False,
        False,
        False,
        True,
        True,
        True,
        False,
        False,
    ]


def test_history_splits_into_pairs_oldest_first():
    history = "00000102RA" + "00" * 19
    codes = history_codes(history)
    assert len(codes) == 24 and codes[:5] == ["00", "00", "01", "02", "RA"]
    with pytest.raises(ValueError):
        history_codes("000")


def test_history_shift_is_one_code_with_newest_last():
    older = "XX" * 3 + "00" * 19 + "01"
    newer = "XX" * 2 + "00" * 19 + "01" + "02"  # shifted left by one code, new month appended
    assert history_shift_consistent(older, newer)
    # a single-character shift (the mistake that first hid the real layout) must not match
    assert not history_shift_consistent("0102" * 12, "1020" * 12)
    assert not history_shift_consistent(newer, older)
    assert not history_shift_consistent("00", "0000")  # different lengths


def test_legacy_deals_are_recognised_by_name():
    assert all(legacy_file(d) for d in ("15SC01", "17SC02", "17SPI1", "18SPI4"))
    assert not any(legacy_file(d) for d in ("22DNA4", "19FTR4", "21HQA1", "25SPH2", "23SPL2"))


def test_column_table_covers_every_position_once():
    assert [c.index for c in COLUMNS] == list(range(1, N_COLUMNS + 1))
    assert len({c.name for c in COLUMNS}) == N_COLUMNS
    assert COLUMNS[0].key == "c01" and COLUMNS[-1].key == "c90"


def test_unverified_columns_are_never_presented_as_known():
    by_name = {c.name: c for c in COLUMNS}
    # the fields the profile leans on must be HIGH confidence
    for name in (
        "delinquency_status",
        "payment_history_24m",
        "credit_score_origination",
        "current_upb",
    ):
        assert by_name[name].confidence == "HIGH", name
    # a placeholder name must never carry a confident label
    for spec in COLUMNS:
        if spec.name.startswith(("col_", "empty_")):
            assert spec.confidence in {"UNKNOWN", "LOW", "EMPTY"}, spec.name
