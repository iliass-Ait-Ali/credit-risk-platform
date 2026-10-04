"""Phase 11 - threshold and cost lab.

V0 used 0.50 because it is scikit-learn's default. That is not a decision, it is
the absence of one: at an 8% base rate with a calibrated score, 0.50 flags almost
nobody.

This module sweeps every threshold, computes the confusion family and an
**explicitly simulated** expected cost at each, and reports the minimum. The cost
matrix is configurable and invented; it is a demonstration of the method, not
banking economics (see ``KNOWN_LIMITATIONS.md`` §1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DISCLAIMER = (
    "SIMULATED ECONOMICS - the cost matrix is invented and configurable; it is "
    "not this or any lender's real cost structure"
)


@dataclass(frozen=True)
class CostMatrix:
    """Simulated cost of each confusion-matrix outcome, in arbitrary units.

    ``false_negative`` is the cost of accepting an applicant who then has payment
    difficulty; ``false_positive`` is the cost of turning away an applicant who
    would have repaid (lost margin plus goodwill).
    """

    false_negative: float
    false_positive: float
    true_positive: float = 0.0
    true_negative: float = 0.0
    currency: str = "simulated units"

    def __post_init__(self) -> None:
        if self.false_negative <= 0 or self.false_positive <= 0:
            raise ValueError("error costs must be positive")

    @property
    def ratio(self) -> float:
        """How many times worse a missed default is than a lost good customer."""
        return self.false_negative / self.false_positive

    def total(self, tn: int, fp: int, fn: int, tp: int) -> float:
        return (
            tn * self.true_negative
            + fp * self.false_positive
            + fn * self.false_negative
            + tp * self.true_positive
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "false_negative": self.false_negative,
            "false_positive": self.false_positive,
            "true_positive": self.true_positive,
            "true_negative": self.true_negative,
            "ratio_fn_to_fp": self.ratio,
            "currency": self.currency,
            "disclaimer": DISCLAIMER,
        }


def threshold_sweep(
    y_true: np.ndarray,
    scores: np.ndarray,
    costs: CostMatrix,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Confusion family, rates and simulated cost at every threshold.

    Vectorised over the sorted score array, so a 1,000-point sweep on 46,000
    applicants is one pass rather than a thousand.
    """
    truth = np.asarray(y_true).ravel().astype(int)
    score = np.asarray(scores, dtype=float).ravel()
    if truth.shape != score.shape:
        raise ValueError("y_true and scores must have the same shape")
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, 1001)

    positives = int(truth.sum())
    negatives = int(truth.size - positives)

    order = np.argsort(score)
    sorted_scores = score[order]
    sorted_truth = truth[order]
    cumulative_positives = np.concatenate([[0], np.cumsum(sorted_truth)])
    cumulative_all = np.arange(len(sorted_truth) + 1)

    # index of the first score >= threshold: everything before it is predicted 0
    cut = np.searchsorted(sorted_scores, thresholds, side="left")
    fn = cumulative_positives[cut]
    predicted_negative = cumulative_all[cut]
    tn = predicted_negative - fn
    tp = positives - fn
    fp = negatives - tn

    total = truth.size
    flagged = tp + fp
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(flagged > 0, tp / np.maximum(flagged, 1), np.nan)
        recall = tp / positives if positives else np.full_like(thresholds, np.nan)
        fpr = fp / negatives if negatives else np.full_like(thresholds, np.nan)
        specificity = tn / negatives if negatives else np.full_like(thresholds, np.nan)

    cost = costs.total(tn, fp, fn, tp)
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "flag_rate": flagged / total,
            "approval_rate": 1 - flagged / total,
            "precision": precision,
            "recall": recall,
            "tpr": recall,
            "fpr": fpr,
            "specificity": specificity,
            "event_capture": recall,
            "expected_cost": cost,
            "cost_per_applicant": cost / total,
        }
    )


def optimal_threshold(sweep: pd.DataFrame) -> dict[str, Any]:
    """The cost-minimising threshold, plus the cost of using 0.50 instead."""
    best = sweep.loc[sweep["expected_cost"].idxmin()]
    default_row = sweep.iloc[(sweep["threshold"] - 0.5).abs().argsort().iloc[0]]
    saving = float(default_row["expected_cost"] - best["expected_cost"])
    return {
        "threshold": float(best["threshold"]),
        "expected_cost": float(best["expected_cost"]),
        "cost_per_applicant": float(best["cost_per_applicant"]),
        "recall": float(best["recall"]),
        "precision": float(best["precision"]),
        "flag_rate": float(best["flag_rate"]),
        "approval_rate": float(best["approval_rate"]),
        "default_threshold": {
            "threshold": float(default_row["threshold"]),
            "expected_cost": float(default_row["expected_cost"]),
            "recall": float(default_row["recall"]),
            "flag_rate": float(default_row["flag_rate"]),
        },
        "cost_saving_versus_default": saving,
        "cost_saving_share": saving / float(default_row["expected_cost"])
        if default_row["expected_cost"]
        else float("nan"),
        "disclaimer": DISCLAIMER,
    }


def sensitivity_analysis(
    y_true: np.ndarray,
    scores: np.ndarray,
    ratios: tuple[float, ...] = (2, 5, 10, 20, 50),
    false_positive_cost: float = 1.0,
) -> pd.DataFrame:
    """How the optimal threshold moves as the FN:FP cost ratio changes.

    This is the honest way to present a threshold whose cost matrix is invented:
    show that the *method* is sound and that the answer depends on an assumption
    the dataset cannot supply.
    """
    rows = []
    for ratio in ratios:
        costs = CostMatrix(
            false_negative=false_positive_cost * ratio,
            false_positive=false_positive_cost,
        )
        sweep = threshold_sweep(y_true, scores, costs)
        best = optimal_threshold(sweep)
        rows.append(
            {
                "fn_to_fp_ratio": ratio,
                "optimal_threshold": best["threshold"],
                "recall": best["recall"],
                "precision": best["precision"],
                "flag_rate": best["flag_rate"],
                "approval_rate": best["approval_rate"],
                "cost_per_applicant": best["cost_per_applicant"],
            }
        )
    return pd.DataFrame(rows)
