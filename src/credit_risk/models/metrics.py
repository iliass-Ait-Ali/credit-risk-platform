"""Canonical metric suite for every model in the platform.

One implementation, used by the baseline reproduction, the champion/challenger
benchmark, calibration, validation and monitoring. V0 recomputed metrics ad hoc
in four different notebooks; that duplication is what this module replaces.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ArrayLike = Iterable[float]


def _as_arrays(y_true: ArrayLike, y_score: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y_true).ravel().astype(int)
    score = np.asarray(y_score).ravel().astype(float)
    if truth.shape != score.shape:
        raise ValueError(f"shape mismatch: y_true{truth.shape} vs y_score{score.shape}")
    if truth.size == 0:
        raise ValueError("empty input")
    unique = set(np.unique(truth).tolist())
    if not unique <= {0, 1}:
        raise ValueError(f"y_true must be binary 0/1, found {sorted(unique)}")
    if score.min() < 0.0 or score.max() > 1.0:
        raise ValueError("y_score must lie in [0, 1]")
    return truth, score


def ks_statistic(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Kolmogorov-Smirnov separation: max(TPR - FPR) over all thresholds."""
    truth, score = _as_arrays(y_true, y_score)
    fpr, tpr, _ = roc_curve(truth, score)
    return float(np.max(tpr - fpr))


def calibration_summary(y_true: ArrayLike, y_score: ArrayLike) -> dict[str, float]:
    """Mean predicted score versus observed event rate.

    ``calibration_bias`` is ``mean(score) - mean(y)``. A class-weighted model
    that has never been recalibrated shows a large positive bias, and its raw
    score must not be reported as a probability.
    """
    truth, score = _as_arrays(y_true, y_score)
    observed = float(truth.mean())
    predicted = float(score.mean())
    return {
        "observed_event_rate": observed,
        "mean_predicted_score": predicted,
        "calibration_bias": predicted - observed,
        "calibration_ratio": predicted / observed if observed > 0 else float("nan"),
    }


def bootstrap_auc_ci(
    y_true: ArrayLike,
    y_score: ArrayLike,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap confidence interval for ROC-AUC."""
    truth, score = _as_arrays(y_true, y_score)
    rng = np.random.default_rng(seed)
    n = truth.size
    draws: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        sample = truth[idx]
        if sample.min() == sample.max():
            continue
        draws.append(roc_auc_score(sample, score[idx]))
    if not draws:
        raise ValueError("bootstrap produced no valid resample")
    values = np.asarray(draws)
    return {
        "auc": float(roc_auc_score(truth, score)),
        "boot_mean": float(values.mean()),
        "ci_low": float(np.quantile(values, alpha / 2)),
        "ci_high": float(np.quantile(values, 1 - alpha / 2)),
        "n_bootstrap": float(len(values)),
    }


def paired_auc_difference_ci(
    y_true: ArrayLike,
    score_a: ArrayLike,
    score_b: ArrayLike,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap CI for AUC(a) - AUC(b) on the **same** rows.

    Comparing two independent confidence intervals is the wrong test: with
    46,000 validation rows each interval is roughly +/-0.008 wide, so two models
    0.014 apart appear to "overlap" even though the difference is decisive. The
    paired test resamples both models on identical indices, so the shared
    sampling noise cancels and only the difference is measured.

    ``significant`` is True when the interval excludes zero.
    """
    truth, a = _as_arrays(y_true, score_a)
    _, b = _as_arrays(y_true, score_b)
    rng = np.random.default_rng(seed)
    n = truth.size
    draws: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        sample = truth[idx]
        if sample.min() == sample.max():
            continue
        draws.append(roc_auc_score(sample, a[idx]) - roc_auc_score(sample, b[idx]))
    if not draws:
        raise ValueError("bootstrap produced no valid resample")
    values = np.asarray(draws)
    low = float(np.quantile(values, alpha / 2))
    high = float(np.quantile(values, 1 - alpha / 2))
    return {
        "difference": float(roc_auc_score(truth, a) - roc_auc_score(truth, b)),
        "boot_mean": float(values.mean()),
        "ci_low": low,
        "ci_high": high,
        "significant": float(low > 0.0 or high < 0.0),
        "n_bootstrap": float(len(values)),
    }


def lift_table(y_true: ArrayLike, y_score: ArrayLike, n_bins: int = 10) -> pd.DataFrame:
    """Decile table with capture rate, lift and cumulative gains.

    Bin 1 is the riskiest decile. ``n_bins`` is clamped to the population size
    so that no bin is empty on small samples.
    """
    truth, score = _as_arrays(y_true, y_score)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    n_bins = min(n_bins, truth.size)
    order = np.argsort(-score, kind="stable")
    truth, score = truth[order], score[order]
    bins = np.array_split(np.arange(truth.size), n_bins)
    base_rate = truth.mean()
    total_events = int(truth.sum())
    rows: list[dict[str, float]] = []
    cumulative_events = 0
    for i, idx in enumerate(bins, start=1):
        events = int(truth[idx].sum())
        cumulative_events += events
        rows.append(
            {
                "bin": i,
                "n": int(idx.size),
                "min_score": float(score[idx].min()),
                "max_score": float(score[idx].max()),
                "events": events,
                "event_rate": events / idx.size,
                "lift": (events / idx.size) / base_rate if base_rate > 0 else float("nan"),
                "cumulative_events": cumulative_events,
                "cumulative_capture": (
                    cumulative_events / total_events if total_events else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class ClassificationReport:
    """Full metric record for one model on one dataset."""

    dataset: str
    n: int
    n_events: int
    event_rate: float
    threshold: float
    roc_auc: float
    pr_auc: float
    brier: float
    log_loss: float
    ks: float
    gini: float
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    specificity: float
    f1: float
    tn: int
    fp: int
    fn: int
    tp: int
    mean_predicted_score: float
    calibration_bias: float
    top_decile_event_rate: float
    top_decile_lift: float
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_scores(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    dataset: str,
    threshold: float = 0.5,
    extras: Mapping[str, Any] | None = None,
) -> ClassificationReport:
    """Compute the canonical metric suite for one set of scores.

    ``threshold`` only affects the confusion-matrix family; ranking and
    calibration metrics are threshold-free.
    """
    truth, score = _as_arrays(y_true, y_score)
    predicted = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    deciles = lift_table(truth, score, n_bins=10)
    top = deciles.iloc[0]
    calibration = calibration_summary(truth, score)
    auc = float(roc_auc_score(truth, score))
    return ClassificationReport(
        dataset=dataset,
        n=int(truth.size),
        n_events=int(truth.sum()),
        event_rate=float(truth.mean()),
        threshold=float(threshold),
        roc_auc=auc,
        pr_auc=float(average_precision_score(truth, score)),
        brier=float(brier_score_loss(truth, score)),
        log_loss=float(log_loss(truth, np.clip(score, 1e-15, 1 - 1e-15))),
        ks=ks_statistic(truth, score),
        gini=2 * auc - 1,
        accuracy=float((predicted == truth).mean()),
        balanced_accuracy=float(balanced_accuracy_score(truth, predicted)),
        precision=float(precision_score(truth, predicted, zero_division=0)),
        recall=float(recall_score(truth, predicted, zero_division=0)),
        specificity=float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        f1=float(f1_score(truth, predicted, zero_division=0)),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        mean_predicted_score=calibration["mean_predicted_score"],
        calibration_bias=calibration["calibration_bias"],
        top_decile_event_rate=float(top["event_rate"]),
        top_decile_lift=float(top["lift"]),
        extras=dict(extras or {}),
    )
