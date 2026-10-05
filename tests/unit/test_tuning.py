"""Tuning discipline: verdict rules, search space, leakage-safe CV."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from credit_risk.tuning.search import (
    NOISE_FLOOR,
    SPACES,
    TuningResult,
    cross_validated_auc,
    lightgbm_space,
    verdict_for,
)
from sklearn.linear_model import LogisticRegression

optuna = pytest.importorskip("optuna")


class TestVerdict:
    def test_improvement_above_noise_is_accepted(self):
        assert verdict_for(NOISE_FLOOR * 2, True).startswith("accepted")

    def test_no_improvement_is_a_clear_rejection(self):
        assert "baseline parameters stand" in verdict_for(-0.001, False)

    def test_improvement_inside_noise_is_not_claimed(self):
        text = verdict_for(NOISE_FLOOR / 2, False)
        assert text.startswith("rejected") and "noise" in text


class TestSpace:
    def test_lightgbm_space_merges_fixed_params(self):
        trial = optuna.trial.FixedTrial(
            {
                "n_estimators": 200,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "max_depth": 5,
                "min_child_samples": 40,
                "subsample": 0.8,
                "colsample_bytree": 0.7,
                "reg_alpha": 0.1,
                "reg_lambda": 0.1,
            }
        )
        params = SPACES["lightgbm"].params(trial)
        assert params["n_jobs"] == -1 and params["n_estimators"] == 200

    def test_search_can_choose_a_smaller_forest_than_the_baseline(self):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampled: list[int] = []

        def objective(trial):
            sampled.append(lightgbm_space(trial)["n_estimators"])
            return 0.0

        optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0)).optimize(
            objective, n_trials=30
        )
        assert min(sampled) < 400


class TestCrossValidatedAuc:
    def test_scores_a_learnable_signal_and_rebuilds_per_fold(self):
        rng = np.random.default_rng(1)
        X = pd.DataFrame({"a": rng.normal(size=600), "b": rng.normal(size=600)})
        y = (X["a"] + rng.normal(scale=0.5, size=600) > 0).astype(int).to_numpy()
        builds: list[dict] = []

        def build(params):
            builds.append(params)
            return LogisticRegression(**params)

        assert cross_validated_auc(build, X, y, {"C": 1.0}, n_splits=3) > 0.8
        assert len(builds) == 3


def test_result_serialises_with_noise_floor():
    result = TuningResult(
        model="lightgbm",
        n_trials=2,
        n_completed=2,
        n_failed=0,
        baseline_cv_auc=0.7,
        best_cv_auc=0.71,
        best_params={"x": 1},
        improvement=0.01,
        accepted=True,
        verdict="ok",
        trials=[{"number": 0, "value": 0.7}],
        seconds=1.234,
    )
    payload = result.to_dict()
    assert payload["noise_floor"] == NOISE_FLOOR and payload["seconds"] == 1.2
    assert len(result.trials_frame()) == 1
