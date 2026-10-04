"""Phase 9 - probability calibration.

A model's raw output ranks applicants. Whether that output is a *probability* is
a separate, testable question, and V0 never asked it: its class-weighted score
averaged 0.392 against an 8.07% event rate and was still labelled a probability.

Nothing here ever sees the test labels. Calibrators are fitted on the validation
split and evaluated on test exactly once, at the end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from credit_risk.models.metrics import calibration_summary, evaluate_scores
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

Method = Literal["identity", "sigmoid", "isotonic"]
EPSILON = 1e-12


class IdentityCalibrator:
    """The null calibrator: pass the score straight through.

    Present so that "uncalibrated" is a first-class competitor in the comparison
    rather than an implicit baseline - sometimes a model is already calibrated
    and adding a calibrator makes it worse.
    """

    method: Method = "identity"

    def fit(self, scores: np.ndarray, y: np.ndarray) -> IdentityCalibrator:
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)


class SigmoidCalibrator:
    """Platt scaling: logistic regression on the log-odds of the raw score.

    Fitting on the log-odds rather than the raw score keeps the mapping
    monotonic in the same space the model works in, so a well-behaved model
    needs only a slope and an intercept correction.
    """

    method: Method = "sigmoid"

    def __init__(self) -> None:
        self._model = LogisticRegression(solver="lbfgs")

    @staticmethod
    def _logit(scores: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(scores, dtype=float), EPSILON, 1 - EPSILON)
        return np.log(clipped / (1 - clipped)).reshape(-1, 1)

    def fit(self, scores: np.ndarray, y: np.ndarray) -> SigmoidCalibrator:
        self._model.fit(self._logit(scores), np.asarray(y).ravel())
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(self._logit(scores))[:, 1]

    @property
    def slope(self) -> float:
        return float(self._model.coef_[0][0])

    @property
    def intercept(self) -> float:
        return float(self._model.intercept_[0])


class IsotonicCalibrator:
    """Non-parametric monotonic mapping; flexible but can overfit small samples."""

    method: Method = "isotonic"

    def __init__(self) -> None:
        self._model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, scores: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        self._model.fit(np.asarray(scores, dtype=float), np.asarray(y).ravel())
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return np.clip(self._model.predict(np.asarray(scores, dtype=float)), 0.0, 1.0)


CALIBRATORS: dict[Method, type[Any]] = {
    "identity": IdentityCalibrator,
    "sigmoid": SigmoidCalibrator,
    "isotonic": IsotonicCalibrator,
}


class CalibratedModel:
    """A fitted pipeline plus its calibrator: the artefact that may say "probability".

    Exposes ``predict_proba`` so it is a drop-in replacement for the raw
    pipeline everywhere downstream (policy, API, explainability).
    """

    def __init__(self, pipeline: Any, calibrator: Any, method: Method) -> None:
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.method = method

    def raw_scores(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.pipeline.predict_proba(X))[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        calibrated = self.calibrator.predict(self.raw_scores(X))
        return np.column_stack([1 - calibrated, calibrated])

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of payment difficulty."""
        return self.calibrator.predict(self.raw_scores(X))


@dataclass(frozen=True)
class CalibrationEvaluation:
    """How one calibration method behaved on one split."""

    method: Method
    dataset: str
    roc_auc: float
    pr_auc: float
    brier: float
    log_loss: float
    mean_predicted: float
    observed_rate: float
    calibration_bias: float
    expected_calibration_error: float
    max_calibration_error: float
    curve_predicted: list[float]
    curve_observed: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "dataset": self.dataset,
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
            "brier": self.brier,
            "log_loss": self.log_loss,
            "mean_predicted": self.mean_predicted,
            "observed_rate": self.observed_rate,
            "calibration_bias": self.calibration_bias,
            "expected_calibration_error": self.expected_calibration_error,
            "max_calibration_error": self.max_calibration_error,
            "curve_predicted": self.curve_predicted,
            "curve_observed": self.curve_observed,
        }


def expected_calibration_error(
    y_true: np.ndarray, scores: np.ndarray, n_bins: int = 20
) -> tuple[float, float]:
    """Bin-weighted mean and max |predicted - observed| over score quantiles.

    Quantile bins rather than equal-width bins: with an 8% event rate almost
    every applicant sits in the bottom equal-width bins, and the resulting
    number would say more about the score distribution than about calibration.
    """
    truth = np.asarray(y_true).ravel().astype(float)
    score = np.asarray(scores, dtype=float).ravel()
    edges = np.unique(np.quantile(score, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return 0.0, 0.0
    index = np.clip(np.digitize(score, edges[1:-1], right=True), 0, len(edges) - 2)

    total = len(score)
    weighted = 0.0
    worst = 0.0
    for b in range(len(edges) - 1):
        mask = index == b
        count = int(mask.sum())
        if count == 0:
            continue
        gap = abs(float(score[mask].mean()) - float(truth[mask].mean()))
        weighted += gap * count / total
        worst = max(worst, gap)
    return weighted, worst


def evaluate_calibration(
    y_true: np.ndarray,
    scores: np.ndarray,
    method: Method,
    dataset: str,
    n_bins: int = 10,
) -> CalibrationEvaluation:
    """Discrimination *and* calibration for one method on one split."""
    report = evaluate_scores(y_true, scores, dataset=dataset)
    summary = calibration_summary(y_true, scores)
    ece, mce = expected_calibration_error(y_true, scores)
    observed, predicted = calibration_curve(
        y_true, scores, n_bins=n_bins, strategy="quantile"
    )
    return CalibrationEvaluation(
        method=method,
        dataset=dataset,
        roc_auc=report.roc_auc,
        pr_auc=report.pr_auc,
        brier=report.brier,
        log_loss=report.log_loss,
        mean_predicted=summary["mean_predicted_score"],
        observed_rate=summary["observed_event_rate"],
        calibration_bias=summary["calibration_bias"],
        expected_calibration_error=ece,
        max_calibration_error=mce,
        curve_predicted=[float(value) for value in predicted],
        curve_observed=[float(value) for value in observed],
    )


def fit_calibrator(method: Method, scores: np.ndarray, y: np.ndarray) -> Any:
    """Fit one calibrator. ``scores`` and ``y`` must come from validation."""
    if method not in CALIBRATORS:
        raise ValueError(f"unknown calibration method {method!r}")
    return CALIBRATORS[method]().fit(scores, y)


def cross_fitted_scores(
    method: Method,
    scores: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Out-of-fold calibrated scores, for honest method selection.

    A calibrator evaluated on the same rows it was fitted on flatters itself, and
    isotonic regression flatters itself most: fitted on 46,000 validation rows it
    reports a *perfect* expected calibration error there while being the worst of
    the three on held-out data. Selecting on in-sample metrics therefore picks the
    most overfitting method, every time.

    Each fold's calibrator is fitted on the other folds and applied to the held-out
    fold, so the resulting scores are never fitted on the row they score.
    """
    from sklearn.model_selection import StratifiedKFold

    scores = np.asarray(scores, dtype=float).ravel()
    truth = np.asarray(y).ravel()
    out = np.empty_like(scores)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_index, score_index in splitter.split(scores.reshape(-1, 1), truth):
        calibrator = fit_calibrator(method, scores[fit_index], truth[fit_index])
        out[score_index] = calibrator.predict(scores[score_index])
    return out


def select_method(
    evaluations: dict[Method, CalibrationEvaluation], auc_tolerance: float = 0.002
) -> dict[str, Any]:
    """Choose a calibration method on evidence, with the rule stated up front.

    1. A method is admissible only if it costs less than ``auc_tolerance`` of
       ROC-AUC against the uncalibrated score - calibration must not be paid for
       with discrimination.
    2. Among admissible methods, pick the lowest log-loss (a proper scoring rule
       that punishes confident errors), breaking ties on Brier.

    Selection reads validation numbers only, and those numbers must come from
    :func:`cross_fitted_scores` - see the note there on why in-sample calibration
    metrics always select the most overfitting method.
    """
    baseline_auc = evaluations["identity"].roc_auc
    admissible = {
        method: evaluation
        for method, evaluation in evaluations.items()
        if baseline_auc - evaluation.roc_auc <= auc_tolerance
    }
    chosen = min(admissible.values(), key=lambda e: (e.log_loss, e.brier))
    return {
        "method": chosen.method,
        "rule": (
            f"lowest validation log-loss among methods costing less than "
            f"{auc_tolerance} ROC-AUC versus the uncalibrated score; ties on Brier"
        ),
        "admissible": sorted(admissible),
        "rejected_for_auc_cost": sorted(set(evaluations) - set(admissible)),
        "fitted_on": "validation split",
        "test_labels_used": False,
    }
