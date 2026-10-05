"""Subgroup measurement: group assignment, reliability flags, disparity screen."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from credit_risk.fairness.subgroups import (
    MIN_RELIABLE_GROUP,
    SubgroupDefinition,
    disparity_summary,
    subgroup_metrics,
)


@pytest.fixture
def population():
    rng = np.random.default_rng(0)
    n = 2000
    frame = pd.DataFrame(
        {
            "CODE_GENDER": rng.choice(["F", "M"], n),
            "AGE_YEARS": rng.uniform(20, 70, n),
            "AMT_INCOME_TOTAL": rng.lognormal(11, 0.4, n),
        }
    )
    risk = np.clip(rng.beta(2, 20, n) + (frame["CODE_GENDER"] == "M").to_numpy() * 0.05, 0, 1)
    truth = (rng.uniform(size=n) < risk).astype(int)
    return frame, truth, risk


DEFINITIONS = (
    SubgroupDefinition("gender", "CODE_GENDER", "categorical"),
    SubgroupDefinition(
        "age_band",
        "AGE_YEARS",
        "binned",
        bins=(0, 30, 45, 200),
        labels=("under_30", "30_to_45", "45_plus"),
    ),
    SubgroupDefinition("income", "AMT_INCOME_TOTAL", "median_split"),
)


class TestAssign:
    def test_categorical_fills_missing(self):
        frame = pd.DataFrame({"c": ["a", None, "b"]})
        out = SubgroupDefinition("c", "c", "categorical").assign(frame)
        assert list(out) == ["a", "MISSING", "b"]

    def test_binned_uses_half_open_bins(self):
        frame = pd.DataFrame({"x": [10.0, 30.0, np.nan]})
        definition = SubgroupDefinition("x", "x", "binned", bins=(0, 30, 100), labels=("lo", "hi"))
        assert list(definition.assign(frame)) == ["lo", "hi", "MISSING"]

    def test_binned_requires_bins_and_labels(self):
        with pytest.raises(ValueError, match="needs bins"):
            SubgroupDefinition("x", "x", "binned").assign(pd.DataFrame({"x": [1.0]}))

    def test_median_split_is_balanced(self):
        frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
        out = SubgroupDefinition("x", "x", "median_split").assign(frame)
        assert list(out) == ["at_or_below_median"] * 2 + ["above_median"] * 2

    def test_unknown_kind_and_missing_column_raise(self):
        frame = pd.DataFrame({"x": [1.0]})
        with pytest.raises(ValueError, match="unknown subgroup kind"):
            SubgroupDefinition("x", "x", "bogus").assign(frame)
        with pytest.raises(KeyError):
            SubgroupDefinition("y", "y", "categorical").assign(frame)


class TestSubgroupMetrics:
    def test_one_row_per_group_with_sizes(self, population):
        frame, truth, risk = population
        metrics = subgroup_metrics(frame, truth, risk, 0.1, DEFINITIONS)
        assert set(metrics["attribute"]) == {"gender", "age_band", "income"}
        gender = metrics[metrics["attribute"] == "gender"]
        assert gender["n"].sum() == len(frame)
        assert gender["share_of_population"].sum() == pytest.approx(1.0)

    def test_large_groups_are_reliable_and_scored(self, population):
        frame, truth, risk = population
        metrics = subgroup_metrics(frame, truth, risk, 0.1, DEFINITIONS)
        gender = metrics[metrics["attribute"] == "gender"]
        assert gender["reliable"].all()
        assert gender["roc_auc"].between(0, 1).all()

    def test_small_groups_are_flagged_unreliable_with_nan_metrics(self, population):
        frame, truth, risk = population
        frame = frame.copy()
        frame.loc[frame.index[:10], "CODE_GENDER"] = "X"
        metrics = subgroup_metrics(frame, truth, risk, 0.1, DEFINITIONS[:1])
        row = metrics[metrics["group"] == "X"].iloc[0]
        assert row["n"] == 10 < MIN_RELIABLE_GROUP
        assert not row["reliable"]
        assert "unstable" in row["warning"]
        assert np.isnan(row["roc_auc"])

    def test_missing_column_is_skipped_not_fatal(self, population):
        frame, truth, risk = population
        extra = (*DEFINITIONS, SubgroupDefinition("ghost", "NOPE", "categorical"))
        metrics = subgroup_metrics(frame, truth, risk, 0.1, extra)
        assert "ghost" not in set(metrics["attribute"])

    def test_deterministic(self, population):
        frame, truth, risk = population
        a = subgroup_metrics(frame, truth, risk, 0.1, DEFINITIONS)
        b = subgroup_metrics(frame, truth, risk, 0.1, DEFINITIONS)
        pd.testing.assert_frame_equal(a, b)


class TestDisparitySummary:
    def _metrics(self, rates):
        return pd.DataFrame(
            {
                "attribute": "a",
                "group": list(rates),
                "reliable": True,
                "flag_rate": list(rates.values()),
                "tpr": [0.5] * len(rates),
                "fpr": [0.1] * len(rates),
                "roc_auc": [0.7, 0.8][: len(rates)],
                "event_rate": [0.05, 0.1][: len(rates)],
            }
        )

    def test_four_fifths_screen_flags_a_wide_gap(self):
        row = disparity_summary(self._metrics({"x": 0.1, "y": 0.4})).iloc[0]
        assert row["four_fifths_ratio"] == pytest.approx(0.25)
        assert not row["passes_four_fifths_screen"]

    def test_close_rates_pass_the_screen(self):
        out = disparity_summary(self._metrics({"x": 0.30, "y": 0.35}))
        assert bool(out.iloc[0]["passes_four_fifths_screen"])

    def test_attribute_with_one_reliable_group_is_omitted(self):
        assert disparity_summary(self._metrics({"x": 0.1})).empty
