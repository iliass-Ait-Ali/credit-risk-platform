"""The gold tables must satisfy their contracts.

These are the named data tests the mission asks for, backed by the contract
runner rather than hand-written one-off queries.
"""

from __future__ import annotations

import json

import pytest

from credit_risk.config.paths import PATHS
from credit_risk.validation.contracts import CONTRACTS


@pytest.fixture(scope="module")
def record() -> dict:
    path = PATHS.reports / "validation" / "data_validation.json"
    if not path.exists():
        pytest.skip("run `python scripts/validate_data.py` first")
    return json.loads(path.read_text(encoding="utf-8"))


def _result(record: dict, table: str, check: str, column: str | None = None) -> dict:
    for entry in record["tables"][table]["results"]:
        if entry["check"] == check and (column is None or entry["column"] == column):
            return entry
    raise AssertionError(f"no {check} result for {table}.{column}")


def test_application_schema(record):
    """Every contracted column exists with the declared shape."""
    assert record["tables"]["application_features"]["status"] == "PASS"
    assert _result(record, "application_features", "column_count")["observed"] == 235


def test_target_binary(record):
    for check in ("minimum", "maximum", "not_null"):
        assert _result(record, "application_features", check, "TARGET")["status"] == "PASS"


def test_unique_sk_id_curr(record):
    for table in CONTRACTS:
        assert _result(record, table, "primary_key_unique")["status"] == "PASS"
        assert _result(record, table, "unique", "SK_ID_CURR")["status"] == "PASS"


def test_no_gold_target_leakage(record):
    """The scoring table must carry no label at all."""
    assert _result(record, "application_scoring", "forbidden_column_absent", "TARGET")[
        "status"
    ] == "PASS"


def test_no_dropped_feature_reaches_either_table(record):
    for table in CONTRACTS:
        entry = _result(
            record, table, "forbidden_column_absent", "BUREAU_DAYS_CREDIT_UPDATE_MAX"
        )
        assert entry["status"] == "PASS"


def test_no_inf_features(record):
    for table in CONTRACTS:
        finite = [
            entry
            for entry in record["tables"][table]["results"]
            if entry["check"] == "finite"
        ]
        assert finite, table
        assert all(entry["status"] == "PASS" for entry in finite)


def test_expected_feature_count(record):
    modelling = _result(record, "application_features", "column_count")
    scoring = _result(record, "application_scoring", "column_count")
    assert modelling["observed"] == modelling["expected"]
    assert scoring["observed"] == scoring["expected"]
    assert modelling["observed"] == scoring["observed"] + 1


def test_relative_offsets_never_point_after_the_application(record):
    for column in ("DAYS_BIRTH", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH"):
        assert (
            _result(record, "application_features", "maximum", column)["status"] == "PASS"
        ), column


def test_no_unseen_categories(record):
    categorical = [
        entry
        for entry in record["tables"]["application_features"]["results"]
        if entry["check"] == "allowed_values"
    ]
    assert len(categorical) >= 4
    assert all(entry["status"] == "PASS" for entry in categorical)


def test_overall_status_is_pass(record):
    assert record["status"] == "PASS"
    assert record["totals"]["FAIL"] == 0
    assert record["totals"]["PASS"] > 200
