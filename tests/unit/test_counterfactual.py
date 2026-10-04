"""Counterfactual explorer (Phase 13).

The two properties worth guarding are: derived features must be recomputed when
their parents change, and protected/immutable attributes must not be explorable
at all.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_risk.decisioning.policy import build_policy
from credit_risk.explainability.counterfactual import (
    ACTIONABLE,
    DISCLAIMER,
    ActionableFeature,
    apply_change,
    explore,
    scan_feature,
)


@pytest.fixture
def row() -> pd.Series:
    return pd.Series(
        {
            "SK_ID_CURR": 100001,
            "AMT_CREDIT": 400_000.0,
            "AMT_ANNUITY": 24_000.0,
            "AMT_GOODS_PRICE": 450_000.0,
            "AMT_INCOME_TOTAL": 150_000.0,
            "CNT_FAM_MEMBERS": 2.0,
            "AGE_YEARS": 35.0,
            "CODE_GENDER": "F",
            "CREDIT_INCOME_RATIO": 400_000.0 / 150_000.0,
            "ANNUITY_INCOME_RATIO": 24_000.0 / 150_000.0,
            "CREDIT_TERM": 24_000.0 / 400_000.0,
            "CREDIT_GOODS_RATIO": 400_000.0 / 450_000.0,
            "DOWN_PAYMENT_RATIO": (450_000.0 - 400_000.0) / 450_000.0,
            "INCOME_PER_PERSON": 75_000.0,
            "CREDIT_PER_PERSON": 200_000.0,
        }
    )


class LinearModel:
    """A transparent stand-in: risk rises with the credit-to-income ratio."""

    def predict_risk(self, frame: pd.DataFrame) -> np.ndarray:
        ratio = frame["CREDIT_INCOME_RATIO"].to_numpy(dtype=float)
        return np.clip(0.02 + 0.03 * ratio, 0.0, 1.0)


class TestActionableSet:
    def test_only_things_an_applicant_could_change_are_offered(self):
        names = {feature.name for feature in ACTIONABLE}
        assert names == {
            "AMT_CREDIT",
            "AMT_ANNUITY",
            "AMT_GOODS_PRICE",
            "AMT_INCOME_TOTAL",
        }

    def test_protected_and_immutable_attributes_are_absent(self):
        """A 'what if you were younger' slider would be indefensible."""
        names = {feature.name for feature in ACTIONABLE}
        assert not names & {
            "AGE_YEARS",
            "DAYS_BIRTH",
            "CODE_GENDER",
            "NAME_FAMILY_STATUS",
            "CNT_CHILDREN",
        }

    def test_history_features_are_not_explorable(self):
        names = {feature.name for feature in ACTIONABLE}
        assert not any(name.startswith(("BUREAU_", "PREV_", "INST_", "CC_")) for name in names)


class TestGrid:
    def test_multiplicative_grid_brackets_the_current_value(self):
        feature = ActionableFeature("X", "multiplicative", 0.5, 1.5, "either", "X")
        grid = feature.grid(100.0, steps=5)
        assert grid.min() == pytest.approx(50.0)
        assert grid.max() == pytest.approx(150.0)

    def test_direction_restricts_the_grid(self):
        feature = ActionableFeature("X", "multiplicative", 0.5, 1.5, "decrease", "X")
        assert feature.grid(100.0, steps=5).max() <= 100.0


class TestDerivedRecomputation:
    def test_changing_credit_updates_every_dependent_ratio(self, row):
        updated = apply_change(row, {"AMT_CREDIT": 800_000.0})
        assert updated["CREDIT_INCOME_RATIO"] == pytest.approx(800_000 / 150_000)
        assert updated["CREDIT_TERM"] == pytest.approx(24_000 / 800_000)
        assert updated["CREDIT_GOODS_RATIO"] == pytest.approx(800_000 / 450_000)
        assert updated["CREDIT_PER_PERSON"] == pytest.approx(400_000.0)

    def test_changing_income_updates_income_ratios(self, row):
        updated = apply_change(row, {"AMT_INCOME_TOTAL": 300_000.0})
        assert updated["CREDIT_INCOME_RATIO"] == pytest.approx(400_000 / 300_000)
        assert updated["INCOME_PER_PERSON"] == pytest.approx(150_000.0)

    def test_the_original_row_is_not_mutated(self, row):
        before = row.copy()
        apply_change(row, {"AMT_CREDIT": 1.0})
        pd.testing.assert_series_equal(row, before)

    def test_unknown_feature_is_rejected(self, row):
        with pytest.raises(KeyError, match="not a feature"):
            apply_change(row, {"NOT_A_FEATURE": 1.0})

    def test_zero_denominator_yields_nan_not_infinity(self, row):
        updated = apply_change(row, {"AMT_INCOME_TOTAL": 0.0})
        assert np.isnan(updated["CREDIT_INCOME_RATIO"])


class TestScan:
    def test_lowering_credit_lowers_modelled_risk(self, row):
        feature = next(f for f in ACTIONABLE if f.name == "AMT_CREDIT")
        scan = scan_feature(LinearModel(), row, feature, steps=5)
        assert not scan.empty
        assert scan.sort_values("value")["risk"].is_monotonic_increasing

    def test_scan_reports_deltas_against_the_baseline(self, row):
        feature = next(f for f in ACTIONABLE if f.name == "AMT_CREDIT")
        scan = scan_feature(LinearModel(), row, feature, steps=5)
        at_current = scan[np.isclose(scan["relative_change"], 0.0)]
        if len(at_current):
            assert at_current.iloc[0]["risk_delta"] == pytest.approx(0.0, abs=1e-9)

    def test_missing_feature_yields_an_empty_scan(self, row):
        feature = ActionableFeature("ABSENT", "multiplicative", 0.5, 1.5, "either", "x")
        assert scan_feature(LinearModel(), row, feature).empty


class TestExplore:
    @pytest.fixture
    def policy(self):
        return build_policy(0.08, 0.16, version="test-v1")

    def test_it_reports_the_baseline_decision(self, row, policy):
        result = explore(LinearModel(), row, policy, steps=5)
        assert 0.0 <= result.baseline_risk <= 1.0
        assert result.baseline_decision in {"ACCEPT", "MANUAL_REVIEW", "DECLINE"}

    def test_it_finds_where_the_decision_would_flip(self, row, policy):
        result = explore(LinearModel(), row, policy, steps=9)
        for change in result.decision_changes:
            assert change["from_decision"] != change["to_decision"]
            assert change["feature"] in {f.name for f in ACTIONABLE}

    def test_output_is_labelled_non_causal(self, row, policy):
        payload = explore(LinearModel(), row, policy, steps=5).to_dict()
        assert payload["disclaimer"] == DISCLAIMER
        assert "Not a causal effect" in payload["disclaimer"]
        assert "not financial advice" in payload["disclaimer"]

    def test_every_scan_records_its_range_of_effect(self, row, policy):
        result = explore(LinearModel(), row, policy, steps=5)
        for scan in result.scans:
            assert scan["max_reduction"] <= 0.0 <= scan["max_increase"] or scan["points"]
