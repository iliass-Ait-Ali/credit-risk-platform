"""PSI and the drift simulation, checked against constructed distributions.

A drift detector that never fires is worthless and a drift detector that always
fires is worse, so both directions are asserted here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_risk.monitoring.drift import (
    PERTURBATIONS,
    PSI_SHIFT,
    PSI_STABLE,
    SIMULATION_LABEL,
    data_quality,
    feature_drift,
    population_stability_index,
    psi_verdict,
    score_drift,
)


class TestPSI:
    def test_identical_distributions_score_zero(self):
        rng = np.random.default_rng(0)
        sample = rng.normal(size=10_000)
        assert population_stability_index(sample, sample) == pytest.approx(0.0, abs=1e-9)

    def test_same_distribution_different_draws_is_stable(self):
        rng = np.random.default_rng(1)
        assert (
            population_stability_index(rng.normal(size=20_000), rng.normal(size=20_000))
            < PSI_STABLE
        )

    def test_a_mean_shift_is_detected(self):
        rng = np.random.default_rng(2)
        reference = rng.normal(size=20_000)
        shifted = rng.normal(loc=1.0, size=20_000)
        assert population_stability_index(reference, shifted) > PSI_SHIFT

    def test_a_variance_change_is_detected(self):
        rng = np.random.default_rng(3)
        reference = rng.normal(size=20_000)
        widened = rng.normal(scale=3.0, size=20_000)
        assert population_stability_index(reference, widened) > PSI_STABLE

    def test_psi_is_non_negative(self):
        rng = np.random.default_rng(4)
        for _ in range(5):
            value = population_stability_index(
                rng.normal(size=5_000), rng.normal(loc=rng.uniform(-2, 2), size=5_000)
            )
            assert value >= 0

    def test_nans_are_ignored_not_counted_as_a_bin(self):
        rng = np.random.default_rng(5)
        reference = rng.normal(size=10_000)
        current = np.concatenate([rng.normal(size=9_000), np.full(1_000, np.nan)])
        assert population_stability_index(reference, current) < PSI_STABLE

    def test_empty_input_returns_nan_not_a_crash(self):
        assert np.isnan(population_stability_index(np.array([]), np.array([1.0])))

    def test_constant_reference_does_not_divide_by_zero(self):
        assert population_stability_index(np.ones(100), np.ones(100)) == 0.0

    def test_verdict_bands(self):
        assert psi_verdict(0.05) == "STABLE"
        assert psi_verdict(0.15) == "MODERATE"
        assert psi_verdict(0.40) == "MAJOR"
        assert psi_verdict(float("nan")) == "UNKNOWN"


class TestFeatureDrift:
    @pytest.fixture
    def frames(self):
        rng = np.random.default_rng(7)
        reference = pd.DataFrame(
            {
                "stable": rng.normal(size=5_000),
                "shifting": rng.normal(size=5_000),
                "text": rng.choice(["a", "b"], 5_000),
            }
        )
        current = pd.DataFrame(
            {
                "stable": rng.normal(size=5_000),
                "shifting": rng.normal(loc=2.0, size=5_000),
                "text": rng.choice(["a", "b"], 5_000),
            }
        )
        return reference, current

    def test_the_drifting_feature_ranks_first(self, frames):
        reference, current = frames
        drift = feature_drift(reference, current, ["stable", "shifting"])
        assert drift.iloc[0]["feature"] == "shifting"
        assert drift.iloc[0]["verdict"] == "MAJOR"

    def test_the_stable_feature_is_not_flagged(self, frames):
        reference, current = frames
        drift = feature_drift(reference, current, ["stable", "shifting"])
        stable = drift[drift["feature"] == "stable"].iloc[0]
        assert stable["verdict"] == "STABLE"

    def test_non_numeric_columns_are_skipped_by_default(self, frames):
        reference, current = frames
        assert "text" not in set(feature_drift(reference, current)["feature"])

    def test_missing_column_in_current_is_skipped_not_fatal(self, frames):
        reference, current = frames
        drift = feature_drift(reference, current.drop(columns=["shifting"]))
        assert "shifting" not in set(drift["feature"])


class TestDataQuality:
    def test_detects_a_dropped_column(self):
        reference = pd.DataFrame({"a": [1.0], "b": [2.0]})
        report = data_quality(reference, reference.drop(columns=["b"]))
        assert report["missing_columns"] == ["b"]
        assert report["schema_intact"] is False

    def test_detects_a_missingness_surge(self):
        reference = pd.DataFrame({"a": [1.0] * 100})
        current = pd.DataFrame({"a": [np.nan] * 50 + [1.0] * 50})
        report = data_quality(reference, current)
        worst = report["largest_missingness_changes"][0]
        assert worst["feature"] == "a"
        assert worst["null_share_delta"] == pytest.approx(0.5)

    def test_clean_data_reports_intact_schema(self):
        frame = pd.DataFrame({"a": [1.0, 2.0]})
        assert data_quality(frame, frame)["schema_intact"] is True


class TestScoreDrift:
    def test_a_score_shift_is_reported(self):
        rng = np.random.default_rng(8)
        reference = rng.beta(2, 20, 10_000)
        current = rng.beta(4, 20, 10_000)
        result = score_drift(reference, current)
        assert result["mean_shift"] > 0
        assert result["psi"] > PSI_STABLE

    def test_no_shift_reads_stable(self):
        rng = np.random.default_rng(9)
        result = score_drift(rng.beta(2, 20, 10_000), rng.beta(2, 20, 10_000))
        assert result["verdict"] == "STABLE"


class TestPerturbations:
    @pytest.fixture
    def frame(self):
        rng = np.random.default_rng(10)
        n = 2_000
        return pd.DataFrame(
            {
                "AMT_INCOME_TOTAL": rng.lognormal(11, 0.4, n),
                "AMT_CREDIT": rng.lognormal(12, 0.4, n),
                "EXT_SOURCE_2": rng.uniform(0, 1, n),
                "EXT_SOURCE_3": rng.uniform(0, 1, n),
                "NAME_EDUCATION_TYPE": rng.choice(["Higher education", "Secondary"], n),
            }
        )

    def test_every_perturbation_is_labelled_and_described(self):
        for perturbation in PERTURBATIONS:
            assert perturbation.name
            assert len(perturbation.description) > 10
            assert len(perturbation.expectation) > 10
        assert "not observed production drift" in SIMULATION_LABEL

    def test_perturbations_do_not_mutate_the_input(self, frame):
        rng = np.random.default_rng(11)
        before = frame.copy()
        for perturbation in PERTURBATIONS:
            perturbation.apply(frame, rng)
        pd.testing.assert_frame_equal(frame, before)

    def test_income_shock_moves_income_only(self, frame):
        rng = np.random.default_rng(12)
        out = PERTURBATIONS[0].apply(frame, rng)
        assert out["AMT_INCOME_TOTAL"].mean() < frame["AMT_INCOME_TOTAL"].mean()
        assert out["AMT_CREDIT"].equals(frame["AMT_CREDIT"])

    def test_missingness_surge_creates_nulls(self, frame):
        rng = np.random.default_rng(13)
        out = PERTURBATIONS[2].apply(frame, rng)
        assert out["EXT_SOURCE_2"].isna().mean() > 0.20
        assert frame["EXT_SOURCE_2"].isna().mean() == 0.0

    def test_each_perturbation_is_detectable(self, frame):
        """A simulation nobody's monitoring can see would prove nothing."""
        rng = np.random.default_rng(14)
        numeric = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "EXT_SOURCE_2", "EXT_SOURCE_3"]
        for perturbation in PERTURBATIONS:
            perturbed = perturbation.apply(frame, rng)
            drift = feature_drift(frame, perturbed, numeric)
            quality = data_quality(frame, perturbed)
            missing = max(
                (abs(e["null_share_delta"]) for e in quality["largest_missingness_changes"]),
                default=0.0,
            )
            categorical_changed = not perturbed["NAME_EDUCATION_TYPE"].equals(
                frame["NAME_EDUCATION_TYPE"]
            )
            assert (
                drift["psi"].max() > PSI_STABLE or missing > 0.05 or categorical_changed
            ), perturbation.name
