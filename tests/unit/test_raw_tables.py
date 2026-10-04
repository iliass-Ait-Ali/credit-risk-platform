"""The raw-table declarations must stay internally consistent.

These are pure metadata tests: no data is read, so they run in milliseconds and
catch a mistyped key or a dangling parent before any 2.5 GB build starts.
"""

from __future__ import annotations

import pytest

from credit_risk.data.raw_tables import (
    APPLICANT_KEY,
    HISTORY_TABLES,
    RAW_TABLES,
    SENTINELS,
)


def test_all_eight_kaggle_tables_are_declared():
    assert len(RAW_TABLES) == 8
    assert set(HISTORY_TABLES) <= set(RAW_TABLES)
    assert "application_train" in RAW_TABLES


def test_every_spec_name_matches_its_key():
    for name, spec in RAW_TABLES.items():
        assert spec.name == name


def test_foreign_keys_point_at_declared_tables():
    for spec in RAW_TABLES.values():
        for parent in spec.foreign_keys.values():
            assert parent in RAW_TABLES, f"{spec.name} references unknown table {parent}"


def test_foreign_key_column_is_a_key_of_its_parent():
    for spec in RAW_TABLES.values():
        for key, parent in spec.foreign_keys.items():
            parent_spec = RAW_TABLES[parent]
            assert key in parent_spec.primary_key, (
                f"{spec.name}.{key} -> {parent} is not that table's primary key"
            )


def test_only_application_train_carries_the_target():
    with_target = [name for name, spec in RAW_TABLES.items() if spec.has_target]
    assert with_target == ["application_train"]


def test_application_tables_are_applicant_level():
    assert RAW_TABLES["application_train"].is_applicant_level
    assert RAW_TABLES["application_test"].is_applicant_level
    assert not RAW_TABLES["bureau"].is_applicant_level


def test_installments_payments_declares_no_primary_key():
    """It genuinely has none; the spec must say so rather than invent one."""
    spec = RAW_TABLES["installments_payments"]
    assert spec.primary_key == ()
    assert "no natural primary key" in spec.notes


def test_history_tables_reach_the_applicant():
    """Every history table joins to SK_ID_CURR directly or through one hop."""
    for name in HISTORY_TABLES:
        spec = RAW_TABLES[name]
        if APPLICANT_KEY in spec.foreign_keys:
            continue
        parents = set(spec.foreign_keys.values())
        assert parents, f"{name} has no path to the applicant"
        assert any(APPLICANT_KEY in RAW_TABLES[p].foreign_keys for p in parents), (
            f"{name} cannot be joined to {APPLICANT_KEY}"
        )


@pytest.mark.parametrize("table", sorted(SENTINELS))
def test_sentinels_are_declared_on_known_tables(table):
    assert table in RAW_TABLES
    assert SENTINELS[table], "an empty sentinel map is a declaration bug"
