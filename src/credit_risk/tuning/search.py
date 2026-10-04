"""Phase 7 - hyperparameter optimisation with Optuna.

V0 claimed tuning as a delivered skill while its ``RandomizedSearchCV`` raised on
all 60 fits and the "optimised" model was never fitted. This module repairs that,
with three rules that matter more than the search algorithm:

1. **The final test split is never touched.** Trials are scored by cross-validation
   *inside the training split*; validation is used only to confirm the winner.
2. **A null result is a result.** If the study cannot beat the untuned baseline by
   more than the noise floor, that is reported and the baseline parameters stay.
3. **Every trial is persisted**, including the failures, so the search can be
   audited rather than believed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

#: Below this, an improvement is indistinguishable from cross-validation noise.
#: Chosen as roughly the standard error of a 3-fold CV AUC on ~215k rows.
NOISE_FLOOR = 0.002


@dataclass
class SearchSpace:
    """A named search space plus the estimator it configures."""

    name: str
    suggest: Callable[[Any], dict[str, Any]]
    fixed: dict[str, Any] = field(default_factory=dict)

    def params(self, trial: Any) -> dict[str, Any]:
        return {**self.fixed, **self.suggest(trial)}


def lightgbm_space(trial: Any) -> dict[str, Any]:
    """Ranges chosen to be searchable but sane for a 215k x 233 tabular problem.

    ``n_estimators`` is included because the untuned baseline showed a 0.077
    train-validation gap: the search must be *able* to choose a smaller forest,
    otherwise it can only overfit harder.
    """
    return {
        "n_estimators": trial.suggest_int("n_estimators", 150, 700, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 95, step=8),
        "max_depth": trial.suggest_int("max_depth", 3, 9),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, step=20),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
    }


LIGHTGBM = SearchSpace(
    name="lightgbm",
    suggest=lightgbm_space,
    fixed={"n_jobs": -1, "verbose": -1, "subsample_freq": 1},
)

SPACES: dict[str, SearchSpace] = {"lightgbm": LIGHTGBM}


@dataclass
class TuningResult:
    """Outcome of one study, including the honest verdict."""

    model: str
    n_trials: int
    n_completed: int
    n_failed: int
    baseline_cv_auc: float
    best_cv_auc: float
    best_params: dict[str, Any]
    improvement: float
    accepted: bool
    verdict: str
    trials: list[dict[str, Any]]
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "n_trials": self.n_trials,
            "n_completed": self.n_completed,
            "n_failed": self.n_failed,
            "baseline_cv_auc": self.baseline_cv_auc,
            "best_cv_auc": self.best_cv_auc,
            "best_params": self.best_params,
            "improvement": self.improvement,
            "noise_floor": NOISE_FLOOR,
            "accepted": self.accepted,
            "verdict": self.verdict,
            "trials": self.trials,
            "seconds": round(self.seconds, 1),
        }

    def trials_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.trials)


def cross_validated_auc(
    build_pipeline: Callable[[dict[str, Any]], Any],
    X: pd.DataFrame,
    y: np.ndarray,
    params: dict[str, Any],
    n_splits: int = 3,
    seed: int = 42,
) -> float:
    """Mean out-of-fold ROC-AUC inside the training split.

    The pipeline is rebuilt per fold so that every preprocessing statistic is
    fitted on that fold's training rows only - tuning on leaked folds would
    reproduce the exact defect this project set out to remove.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores: list[float] = []
    for fit_index, score_index in splitter.split(X, y):
        pipeline = build_pipeline(params)
        pipeline.fit(X.iloc[fit_index], y[fit_index])
        probabilities = pipeline.predict_proba(X.iloc[score_index])[:, 1]
        scores.append(float(roc_auc_score(y[score_index], probabilities)))
    return float(np.mean(scores))


def verdict_for(improvement: float, accepted: bool) -> str:
    if accepted:
        return (
            f"accepted: cross-validated AUC improved by {improvement:+.4f}, above the "
            f"{NOISE_FLOOR} noise floor"
        )
    if improvement <= 0:
        return (
            f"rejected: the search found nothing better than the untuned baseline "
            f"({improvement:+.4f}). The baseline parameters stand."
        )
    return (
        f"rejected: improvement {improvement:+.4f} is below the {NOISE_FLOOR} noise "
        "floor, i.e. indistinguishable from cross-validation variance. Shipping it "
        "would be claiming a gain the evidence does not support."
    )
