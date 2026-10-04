"""Invariants of the silver feature declarations.

Metadata only — no data is read, so these run in milliseconds and fail before a
malformed declaration reaches a 58-million-row build.
"""

from __future__ import annotations

import pytest

from credit_risk.features.specs import (
    SILVER_BLOCKS,
    all_features,
    kept_feature_names,
)

AVAILABILITY = {"pre-application", "contractual", "post-application"}
RISK = {"NONE", "LOW", "LEAKAGE"}
DECISION = {"KEEP", "DROP"}


def test_feature_names_are_globally_unique():
    names = [feature.name for feature in all_features()]
    duplicates = {name for name in names if names.count(name) > 1}
    assert not duplicates


def test_every_field_uses_a_declared_vocabulary():
    for feature in all_features():
        assert feature.availability in AVAILABILITY, feature.name
        assert feature.leakage_risk in RISK, feature.name
        assert feature.decision in DECISION, feature.name


def test_every_feature_carries_a_definition_and_a_reason():
    """Also guards against a stray comma turning a wrapped string into a tuple."""
    for feature in all_features():
        assert isinstance(feature.definition, str), feature.name
        assert isinstance(feature.reason, str), feature.name
        assert isinstance(feature.expr, str), feature.name
        assert len(feature.definition) > 10, feature.name
        assert len(feature.reason) > 10, feature.name


def test_post_application_features_are_always_dropped():
    """The core leakage rule: if it can post-date the application, it cannot be used."""
    for feature in all_features():
        if feature.availability == "post-application":
            assert feature.leakage_risk == "LEAKAGE", feature.name
            assert feature.decision == "DROP", feature.name


def test_leakage_flagged_features_are_never_kept():
    for feature in all_features():
        if feature.leakage_risk == "LEAKAGE":
            assert feature.decision == "DROP", feature.name


def test_at_least_one_leakage_case_is_declared():
    """V0 shipped no leakage analysis at all; an empty matrix would be a red flag."""
    dropped = [f for f in all_features() if f.decision == "DROP"]
    assert dropped, "no availability analysis was actually performed"
    assert any("measured" in f.reason for f in dropped)


def test_kept_features_exclude_dropped_ones():
    kept = set(kept_feature_names())
    dropped = {f.name for f in all_features() if f.decision == "DROP"}
    assert kept & dropped == set()
    assert len(kept) + len(dropped) == len(all_features())


def test_every_block_declares_sources_and_features():
    for block in SILVER_BLOCKS:
        assert block.source_tables, block.name
        assert block.features, block.name
        assert block.kept, f"{block.name} kept nothing"
        assert len(block.grain_note) > 10, block.name


def test_generated_sql_selects_exactly_the_kept_features():
    relations = {table: f"tbl_{table}" for block in SILVER_BLOCKS for table in block.source_tables}
    for block in SILVER_BLOCKS:
        sql = block.build_sql(relations)
        assert sql.startswith("SELECT SK_ID_CURR")
        assert sql.rstrip().endswith("GROUP BY SK_ID_CURR")
        for feature in block.kept:
            assert f"AS {feature.name}" in sql, feature.name
        for feature in block.features:
            if feature.decision == "DROP":
                assert f"AS {feature.name}" not in sql, feature.name


@pytest.mark.parametrize("block", SILVER_BLOCKS, ids=lambda b: b.name)
def test_every_source_table_placeholder_is_substituted(block):
    relations = {table: f"tbl_{table}" for table in block.source_tables}
    sql = block.build_sql(relations)
    assert "{" not in sql and "}" not in sql


def test_ratio_features_guard_their_denominator():
    """A ratio over a summed denominator must use nullif, or it can emit inf."""
    for feature in all_features():
        if feature.aggregation in {"ratio", "mean of ratio", "max of ratio", "min of ratio"}:
            uses_group_size = "/ count(*)" in feature.expr
            assert uses_group_size or "nullif" in feature.expr, feature.name
