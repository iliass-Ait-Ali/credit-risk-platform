"""Calibration must fix miscalibration without destroying discrimination.

The headline fixture reproduces the V0 failure mode — a class-weighted score
whose mean is ~5x the event rate — and asserts that each calibrator repairs it.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk.calibration.calibrate import (
    CalibratedModel,
    IdentityCalibrator,
    IsotonicCalibrator,
    SigmoidCalibrator,
    evaluate_calibration,
    expected_calibration_error,
    fit_calibrator,
    select_method,
)


@pytest.fixture(scope="module")
def miscalibrated():
    """Ranks well (AUC ~0.78) but its mean score is ~5x the 8% event rate."""
    rng = np.random.default_rng(11)
    n = 20_000
    latent = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(latent * 1.1 - 2.6)))).astype(int)
    inflated = 1 / (1 + np.exp(-(latent * 1.1 - 0.35)))
    return y, np.clip(inflated, 1e-6, 1 - 1e-6)


@pytest.fixture(scope="module")
def halves(miscalibrated):
    y, scores = miscalibrated
    half = len(y) // 2
    return (y[:half], scores[:half]), (y[half:], scores[half:])


class TestFixtureIsActuallyBroken:
    def test_it_discriminates(self, miscalibrated):
        y, scores = miscalibrated
        assert roc_auc_score(y, scores) > 0.70

    def test_but_is_badly_calibrated(self, miscalibrated):
        y, scores = miscalibrated
        assert scores.mean() > 3 * y.mean()


class TestIdentityCalibrator:
    def test_passes_scores_through(self, miscalibrated):
        y, scores = miscalibrated
        out = IdentityCalibrator().fit(scores, y).predict(scores)
        np.testing.assert_allclose(out, scores)

    def test_clips_out_of_range_input(self):
        out = IdentityCalibrator().predict(np.array([-0.5, 0.5, 1.5]))
        assert out.min() >= 0.0 and out.max() <= 1.0


class TestSigmoidCalibrator:
    def test_removes_the_bias(self, halves):
        (y_fit, s_fit), (y_eval, s_eval) = halves
        calibrator = SigmoidCalibrator().fit(s_fit, y_fit)
        calibrated = calibrator.predict(s_eval)
        assert abs(calibrated.mean() - y_eval.mean()) < 0.01
        assert abs(s_eval.mean() - y_eval.mean()) > 0.10

    def test_preserves_ranking_exactly(self, halves):
        (y_fit, s_fit), (y_eval, s_eval) = halves
        calibrator = SigmoidCalibrator().fit(s_fit, y_fit)
        assert roc_auc_score(y_eval, calibrator.predict(s_eval)) == pytest.approx(
            roc_auc_score(y_eval, s_eval), abs=1e-12
        )

    def test_exposes_its_parameters(self, halves):
        (y_fit, s_fit), _ = halves
        calibrator = SigmoidCalibrator().fit(s_fit, y_fit)
        assert isinstance(calibrator.slope, float)
        assert isinstance(calibrator.intercept, float)
        assert calibrator.slope > 0, "a negative slope would invert the ranking"

    def test_output_stays_in_range(self, halves):
        (y_fit, s_fit), (_, s_eval) = halves
        out = SigmoidCalibrator().fit(s_fit, y_fit).predict(s_eval)
        assert out.min() >= 0.0 and out.max() <= 1.0


class TestIsotonicCalibrator:
    def test_removes_the_bias(self, halves):
        (y_fit, s_fit), (y_eval, s_eval) = halves
        calibrated = IsotonicCalibrator().fit(s_fit, y_fit).predict(s_eval)
        assert abs(calibrated.mean() - y_eval.mean()) < 0.01

    def test_is_monotonic(self, halves):
        (y_fit, s_fit), _ = halves
        calibrator = IsotonicCalibrator().fit(s_fit, y_fit)
        grid = np.linspace(0.001, 0.999, 200)
        out = calibrator.predict(grid)
        assert np.all(np.diff(out) >= -1e-12)

    def test_never_leaves_the_unit_interval(self, halves):
        (y_fit, s_fit), _ = halves
        out = IsotonicCalibrator().fit(s_fit, y_fit).predict(np.array([0.0, 1.0]))
        assert out.min() >= 0.0 and out.max() <= 1.0


class TestExpectedCalibrationError:
    def test_perfect_calibration_scores_near_zero(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(0.02, 0.4, 40_000)
        y = (rng.random(40_000) < p).astype(int)
        ece, mce = expected_calibration_error(y, p)
        assert ece < 0.02
        assert mce < 0.06

    def test_biased_scores_score_high(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(0.02, 0.4, 20_000)
        y = (rng.random(20_000) < p).astype(int)
        ece, _ = expected_calibration_error(y, np.clip(p + 0.3, 0, 1))
        assert ece > 0.25

    def test_degenerate_input_does_not_crash(self):
        ece, mce = expected_calibration_error(np.array([0, 1]), np.array([0.5, 0.5]))
        assert ece >= 0.0 and mce >= 0.0


class TestSelection:
    def test_prefers_a_calibrated_method_over_the_broken_one(self, halves):
        (y_fit, s_fit), (y_eval, s_eval) = halves
        evaluations = {}
        for method in ("identity", "sigmoid", "isotonic"):
            calibrator = fit_calibrator(method, s_fit, y_fit)
            evaluations[method] = evaluate_calibration(
                y_eval, calibrator.predict(s_eval), method, "validation"
            )
        decision = select_method(evaluations)
        assert decision["method"] != "identity"
        assert decision["test_labels_used"] is False
        assert decision["fitted_on"] == "validation split"

    def test_keeps_identity_when_the_model_is_already_calibrated(self):
        rng = np.random.default_rng(5)
        p = rng.uniform(0.02, 0.3, 20_000)
        y = (rng.random(20_000) < p).astype(int)
        evaluations = {}
        for method in ("identity", "sigmoid", "isotonic"):
            calibrator = fit_calibrator(method, p, y)
            evaluations[method] = evaluate_calibration(
                y, calibrator.predict(p), method, "validation"
            )
        # identity must at least remain admissible; it cannot cost AUC.
        assert "identity" in select_method(evaluations)["admissible"]

    def test_unknown_method_is_rejected(self):
        with pytest.raises(ValueError, match="unknown calibration method"):
            fit_calibrator("magic", np.array([0.1]), np.array([0]))  # type: ignore[arg-type]


class TestCalibratedModel:
    class _Pipeline:
        def __init__(self, scores):
            self._scores = scores

        def predict_proba(self, X):
            return np.column_stack([1 - self._scores, self._scores])

    def test_predict_proba_matches_predict_risk(self, halves):
        (y_fit, s_fit), (_, s_eval) = halves
        model = CalibratedModel(
            self._Pipeline(s_eval), SigmoidCalibrator().fit(s_fit, y_fit), "sigmoid"
        )
        proba = model.predict_proba(None)
        np.testing.assert_allclose(proba[:, 1], model.predict_risk(None))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)

    def test_raw_scores_remain_available(self, halves):
        (y_fit, s_fit), (_, s_eval) = halves
        model = CalibratedModel(
            self._Pipeline(s_eval), SigmoidCalibrator().fit(s_fit, y_fit), "sigmoid"
        )
        np.testing.assert_allclose(model.raw_scores(None), s_eval)
        assert model.predict_risk(None).mean() < model.raw_scores(None).mean()
