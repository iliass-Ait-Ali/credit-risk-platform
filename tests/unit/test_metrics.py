"""Unit tests for the canonical metric suite.

These test the formulas against closed-form expectations, not against whatever
the implementation happens to return.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk.models.metrics import (
    bootstrap_auc_ci,
    calibration_summary,
    evaluate_scores,
    ks_statistic,
    lift_table,
)


class TestInputValidation:
    def test_rejects_shape_mismatch(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            evaluate_scores([0, 1, 0], [0.1, 0.2], dataset="t")

    def test_rejects_non_binary_target(self):
        with pytest.raises(ValueError, match="binary"):
            evaluate_scores([0, 1, 2], [0.1, 0.2, 0.3], dataset="t")

    def test_rejects_scores_outside_unit_interval(self):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            evaluate_scores([0, 1], [0.5, 1.4], dataset="t")

    def test_rejects_empty_input(self):
        with pytest.raises(ValueError, match="empty"):
            evaluate_scores([], [], dataset="t")


class TestKnownValues:
    def test_perfect_separation(self):
        y = [0, 0, 1, 1]
        scores = [0.1, 0.2, 0.8, 0.9]
        report = evaluate_scores(y, scores, dataset="t", threshold=0.5)
        assert report.roc_auc == 1.0
        assert report.ks == 1.0
        assert report.gini == 1.0
        assert (report.tn, report.fp, report.fn, report.tp) == (2, 0, 0, 2)
        assert report.precision == 1.0 and report.recall == 1.0

    def test_confusion_matrix_and_derived_rates(self):
        # 2 events, 3 non-events; threshold 0.5 -> TP=1 FN=1 FP=1 TN=2
        y = [1, 1, 0, 0, 0]
        scores = [0.9, 0.2, 0.7, 0.1, 0.05]
        report = evaluate_scores(y, scores, dataset="t", threshold=0.5)
        assert (report.tn, report.fp, report.fn, report.tp) == (2, 1, 1, 1)
        assert report.precision == pytest.approx(0.5)
        assert report.recall == pytest.approx(0.5)
        assert report.specificity == pytest.approx(2 / 3)
        assert report.f1 == pytest.approx(0.5)
        assert report.balanced_accuracy == pytest.approx((0.5 + 2 / 3) / 2)
        assert report.accuracy == pytest.approx(3 / 5)

    def test_threshold_shifts_only_the_confusion_family(self):
        y = [1, 1, 0, 0, 0]
        scores = [0.9, 0.2, 0.7, 0.1, 0.05]
        low = evaluate_scores(y, scores, dataset="t", threshold=0.15)
        high = evaluate_scores(y, scores, dataset="t", threshold=0.75)
        assert low.roc_auc == high.roc_auc
        assert low.brier == high.brier
        assert low.recall > high.recall

    def test_brier_is_mean_squared_error(self):
        y = np.array([1, 0, 1, 0])
        scores = np.array([0.8, 0.3, 0.6, 0.1])
        report = evaluate_scores(y, scores, dataset="t")
        assert report.brier == pytest.approx(float(np.mean((scores - y) ** 2)))

    def test_gini_is_twice_auc_minus_one(self, separable_scores):
        y, scores = separable_scores
        report = evaluate_scores(y, scores, dataset="t")
        assert report.gini == pytest.approx(2 * roc_auc_score(y, scores) - 1)


class TestCalibrationSummary:
    def test_bias_is_mean_score_minus_event_rate(self):
        y = [0] * 90 + [1] * 10
        scores = [0.4] * 100
        summary = calibration_summary(y, scores)
        assert summary["observed_event_rate"] == pytest.approx(0.10)
        assert summary["mean_predicted_score"] == pytest.approx(0.40)
        assert summary["calibration_bias"] == pytest.approx(0.30)
        assert summary["calibration_ratio"] == pytest.approx(4.0)

    def test_perfectly_calibrated_constant_predictor_has_zero_bias(self):
        y = [0] * 92 + [1] * 8
        summary = calibration_summary(y, [0.08] * 100)
        assert summary["calibration_bias"] == pytest.approx(0.0)


class TestKs:
    def test_ks_of_a_random_scorer_is_small(self, rng):
        y = rng.integers(0, 2, 5000)
        scores = rng.random(5000)
        assert ks_statistic(y, scores) < 0.10

    def test_ks_bounds(self, separable_scores):
        y, scores = separable_scores
        assert 0.0 <= ks_statistic(y, scores) <= 1.0


class TestLiftTable:
    def test_bins_partition_the_population(self, separable_scores):
        y, scores = separable_scores
        table = lift_table(y, scores, n_bins=10)
        assert len(table) == 10
        assert table["n"].sum() == len(y)
        assert table["events"].sum() == int(np.sum(y))

    def test_top_bin_is_the_riskiest(self, separable_scores):
        y, scores = separable_scores
        table = lift_table(y, scores, n_bins=10)
        assert table.loc[0, "lift"] > 1.0
        assert table.loc[0, "min_score"] >= table.loc[1, "max_score"]

    def test_cumulative_capture_ends_at_one(self, separable_scores):
        y, scores = separable_scores
        table = lift_table(y, scores, n_bins=10)
        assert table["cumulative_capture"].iloc[-1] == pytest.approx(1.0)
        assert table["cumulative_capture"].is_monotonic_increasing


class TestBootstrap:
    def test_interval_brackets_the_point_estimate(self, separable_scores):
        y, scores = separable_scores
        result = bootstrap_auc_ci(y, scores, n_bootstrap=200, seed=42)
        assert result["ci_low"] < result["auc"] < result["ci_high"]

    def test_is_deterministic_for_a_fixed_seed(self, separable_scores):
        y, scores = separable_scores
        first = bootstrap_auc_ci(y, scores, n_bootstrap=100, seed=1)
        second = bootstrap_auc_ci(y, scores, n_bootstrap=100, seed=1)
        assert first == second
