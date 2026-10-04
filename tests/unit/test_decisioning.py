"""Policy bands and the threshold sweep, checked against hand-worked values.

The sweep is vectorised for speed, which is exactly the kind of code that can be
subtly wrong at the boundaries — so every confusion count below is derived by
hand from a tiny fixture first.
"""

from __future__ import annotations

import numpy as np
import pytest

from credit_risk.decisioning.policy import (
    SIMULATED,
    DecisionPolicy,
    RiskBand,
    build_policy,
)
from credit_risk.decisioning.threshold import (
    CostMatrix,
    optimal_threshold,
    sensitivity_analysis,
    threshold_sweep,
)


@pytest.fixture
def policy() -> DecisionPolicy:
    return build_policy(review_threshold=0.10, decline_threshold=0.20, version="test-v1")


class TestPolicyStructure:
    def test_bands_cover_the_whole_unit_interval(self, policy):
        for risk in (0.0, 0.049, 0.05, 0.0999, 0.10, 0.1999, 0.20, 0.99, 1.0):
            assert policy.band_for(risk) is not None

    def test_band_boundaries_are_exclusive_upper(self, policy):
        assert policy.band_for(0.0499).name == "LOW"
        assert policy.band_for(0.05).name == "MEDIUM"
        assert policy.band_for(0.0999).name == "MEDIUM"
        assert policy.band_for(0.10).name == "HIGH"
        assert policy.band_for(0.1999).name == "HIGH"
        assert policy.band_for(0.20).name == "VERY_HIGH"

    def test_actions_follow_the_bands(self, policy):
        assert policy.decide(0.01)["simulated_decision"] == "ACCEPT"
        assert policy.decide(0.07)["simulated_decision"] == "ACCEPT"
        assert policy.decide(0.15)["simulated_decision"] == "MANUAL_REVIEW"
        assert policy.decide(0.90)["simulated_decision"] == "DECLINE"

    def test_every_decision_is_labelled_simulated(self, policy):
        decision = policy.decide(0.5)
        assert decision["disclaimer"] == SIMULATED
        assert "not a real lending decision" in decision["disclaimer"]

    def test_decision_carries_the_policy_version(self, policy):
        assert policy.decide(0.5)["policy_version"] == "test-v1"

    def test_out_of_range_risk_is_rejected(self, policy):
        with pytest.raises(ValueError, match="probability"):
            policy.decide(1.4)
        with pytest.raises(ValueError, match="probability"):
            policy.decide(-0.1)


class TestPolicyValidation:
    def test_last_band_must_be_unbounded(self):
        with pytest.raises(ValueError, match="unbounded"):
            DecisionPolicy(
                version="bad",
                review_threshold=0.1,
                decline_threshold=0.2,
                bands=(RiskBand("LOW", 0.5, "ACCEPT", "x"),),
            )

    def test_bands_must_ascend(self):
        with pytest.raises(ValueError, match="ascending"):
            DecisionPolicy(
                version="bad",
                review_threshold=0.1,
                decline_threshold=0.2,
                bands=(
                    RiskBand("LOW", 0.5, "ACCEPT", "x"),
                    RiskBand("MEDIUM", 0.2, "ACCEPT", "x"),
                    RiskBand("HIGH", float("inf"), "DECLINE", "x"),
                ),
            )

    def test_decline_cannot_precede_review(self):
        with pytest.raises(ValueError, match="review <= decline"):
            build_policy(review_threshold=0.3, decline_threshold=0.1, version="bad")


class TestPolicyBatch:
    def test_batch_matches_single_decisions(self, policy):
        risks = np.array([0.01, 0.07, 0.15, 0.90])
        batch = policy.decide_batch(risks)
        singles = [policy.decide(r)["simulated_decision"] for r in risks]
        assert list(batch["simulated_decision"]) == singles

    def test_action_rates_sum_to_one(self, policy):
        rng = np.random.default_rng(0)
        rates = policy.action_rates(rng.uniform(0, 0.4, 1000))
        assert sum(rates.values()) == pytest.approx(1.0)

    def test_batch_rejects_out_of_range(self, policy):
        with pytest.raises(ValueError, match="probabilities"):
            policy.decide_batch(np.array([0.1, 1.5]))


class TestCostMatrix:
    def test_ratio(self):
        assert CostMatrix(false_negative=10, false_positive=2).ratio == 5.0

    def test_total_is_a_weighted_sum(self):
        costs = CostMatrix(false_negative=10, false_positive=1)
        assert costs.total(tn=100, fp=5, fn=3, tp=2) == 5 * 1 + 3 * 10

    def test_zero_cost_is_rejected(self):
        with pytest.raises(ValueError, match="positive"):
            CostMatrix(false_negative=0, false_positive=1)


class TestThresholdSweep:
    """Fixture: scores 0.1, 0.3, 0.6, 0.8 with labels 0, 1, 0, 1."""

    @pytest.fixture
    def data(self):
        return np.array([0, 1, 0, 1]), np.array([0.1, 0.3, 0.6, 0.8])

    def test_confusion_counts_at_a_known_threshold(self, data):
        y, scores = data
        sweep = threshold_sweep(y, scores, CostMatrix(10, 1), np.array([0.5]))
        row = sweep.iloc[0]
        # flagged: 0.6 (label 0 -> FP) and 0.8 (label 1 -> TP)
        assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (1, 1, 1, 1)

    def test_threshold_zero_flags_everyone(self, data):
        y, scores = data
        row = threshold_sweep(y, scores, CostMatrix(10, 1), np.array([0.0])).iloc[0]
        assert row["flag_rate"] == 1.0
        assert row["recall"] == 1.0
        assert row["tn"] == 0

    def test_threshold_above_max_flags_nobody(self, data):
        y, scores = data
        row = threshold_sweep(y, scores, CostMatrix(10, 1), np.array([1.0])).iloc[0]
        assert row["flag_rate"] == 0.0
        assert row["recall"] == 0.0
        assert row["fn"] == 2

    def test_boundary_is_inclusive_of_the_threshold(self, data):
        y, scores = data
        row = threshold_sweep(y, scores, CostMatrix(10, 1), np.array([0.3])).iloc[0]
        # 0.3 itself must be flagged
        assert row["tp"] == 2

    def test_counts_always_add_up(self, data):
        y, scores = data
        sweep = threshold_sweep(y, scores, CostMatrix(10, 1))
        total = sweep["tn"] + sweep["fp"] + sweep["fn"] + sweep["tp"]
        assert (total == len(y)).all()

    def test_recall_is_monotonically_non_increasing(self):
        rng = np.random.default_rng(1)
        y = (rng.random(2000) < 0.1).astype(int)
        scores = rng.uniform(size=2000)
        sweep = threshold_sweep(y, scores, CostMatrix(10, 1))
        assert (np.diff(sweep["recall"].to_numpy()) <= 1e-12).all()

    def test_approval_rate_is_monotonically_non_decreasing(self):
        rng = np.random.default_rng(1)
        y = (rng.random(2000) < 0.1).astype(int)
        scores = rng.uniform(size=2000)
        sweep = threshold_sweep(y, scores, CostMatrix(10, 1))
        assert (np.diff(sweep["approval_rate"].to_numpy()) >= -1e-12).all()

    def test_shape_mismatch_is_rejected(self):
        with pytest.raises(ValueError, match="same shape"):
            threshold_sweep(np.array([0, 1]), np.array([0.1]), CostMatrix(10, 1))


class TestOptimalThreshold:
    @pytest.fixture
    def realistic(self):
        rng = np.random.default_rng(4)
        n = 20_000
        latent = rng.normal(size=n)
        y = (rng.random(n) < 1 / (1 + np.exp(-(latent - 2.4)))).astype(int)
        scores = 1 / (1 + np.exp(-(latent - 2.4)))
        return y, scores

    def test_optimum_beats_the_default_threshold(self, realistic):
        y, scores = realistic
        sweep = threshold_sweep(y, scores, CostMatrix(10, 1))
        best = optimal_threshold(sweep)
        assert best["expected_cost"] <= best["default_threshold"]["expected_cost"]
        assert best["cost_saving_versus_default"] >= 0

    def test_optimum_is_far_below_the_default(self, realistic):
        """The whole point of Phase 11: 0.50 is nowhere near optimal at 8% prevalence."""
        y, scores = realistic
        best = optimal_threshold(threshold_sweep(y, scores, CostMatrix(10, 1)))
        assert best["threshold"] < 0.30

    def test_result_carries_the_simulation_disclaimer(self, realistic):
        y, scores = realistic
        assert "SIMULATED" in optimal_threshold(
            threshold_sweep(y, scores, CostMatrix(10, 1))
        )["disclaimer"]


class TestSensitivity:
    def test_higher_false_negative_cost_lowers_the_threshold(self):
        rng = np.random.default_rng(6)
        n = 20_000
        latent = rng.normal(size=n)
        y = (rng.random(n) < 1 / (1 + np.exp(-(latent - 2.4)))).astype(int)
        scores = 1 / (1 + np.exp(-(latent - 2.4)))
        table = sensitivity_analysis(y, scores, ratios=(2, 10, 50))
        thresholds = table["optimal_threshold"].to_numpy()
        assert thresholds[0] >= thresholds[-1]
        assert table["recall"].iloc[-1] >= table["recall"].iloc[0]
