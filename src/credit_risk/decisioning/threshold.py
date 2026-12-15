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

    def total(self, tn: Any, fp: Any, fn: Any, tp: Any) -> Any:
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


@dataclass(frozen=True)
class ReviewAssumptions:
    """Simulated cost and quality of the manual-review step.

    The served policy has three actions, but a cost matrix only prices two. These
    numbers price the third: an analyst costs ``handling_cost`` per file, declines
    a reviewed payment-difficulty case with probability ``catch_rate`` and approves
    a reviewed good applicant with probability ``clear_rate``. ``capacity`` is the
    largest share of applicants the review team can absorb. All four are invented,
    exactly like the cost matrix they extend.
    """

    handling_cost: float
    catch_rate: float
    clear_rate: float
    capacity: float = 1.0

    def __post_init__(self) -> None:
        if self.handling_cost < 0:
            raise ValueError("handling_cost must be non-negative")
        for name in ("catch_rate", "clear_rate"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not 0.0 < self.capacity <= 1.0:
            raise ValueError("capacity must lie in (0, 1]")

    def event_cost(self, costs: CostMatrix) -> float:
        """Expected cost of sending one payment-difficulty case to review."""
        return (
            self.handling_cost
            + self.catch_rate * costs.true_positive
            + (1 - self.catch_rate) * costs.false_negative
        )

    def non_event_cost(self, costs: CostMatrix) -> float:
        """Expected cost of sending one good applicant to review."""
        return (
            self.handling_cost
            + self.clear_rate * costs.true_negative
            + (1 - self.clear_rate) * costs.false_positive
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "handling_cost": self.handling_cost,
            "catch_rate": self.catch_rate,
            "clear_rate": self.clear_rate,
            "capacity": self.capacity,
            "disclaimer": DISCLAIMER,
        }


def band_policy_grid(
    y_true: np.ndarray,
    scores: np.ndarray,
    costs: CostMatrix,
    review: ReviewAssumptions,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Simulated cost of every (review, decline) threshold pair.

    Scores below ``review_threshold`` are accepted, scores at or above
    ``decline_threshold`` are declined and the rest go to manual review. A pair
    with ``review_threshold == decline_threshold`` sends nobody to review, so the
    binary reject rule is one row of this grid and the best three-action policy
    can never cost more than the best binary rule.
    """
    truth = np.asarray(y_true).ravel().astype(int)
    score = np.asarray(scores, dtype=float).ravel()
    if truth.shape != score.shape:
        raise ValueError("y_true and scores must have the same shape")
    if thresholds is None:
        thresholds = np.round(np.linspace(0.0, 0.6, 601), 6)
    thresholds = np.asarray(thresholds, dtype=float)

    order = np.argsort(score)
    sorted_scores = score[order]
    cumulative_events = np.concatenate([[0], np.cumsum(truth[order])])
    cut = np.searchsorted(sorted_scores, thresholds, side="left")
    below = cut.astype(float)  # applicants scoring under each threshold
    events_below = cumulative_events[cut].astype(float)

    r, d = np.meshgrid(np.arange(len(thresholds)), np.arange(len(thresholds)), indexing="ij")
    valid = thresholds[r] <= thresholds[d]
    r, d = r[valid], d[valid]

    total = truth.size
    events = float(truth.sum())
    accept_events = events_below[r]
    accept_good = below[r] - accept_events
    review_events = events_below[d] - events_below[r]
    review_good = below[d] - below[r] - review_events
    decline_events = events - events_below[d]
    decline_good = total - below[d] - decline_events

    cost = (
        accept_events * costs.false_negative
        + accept_good * costs.true_negative
        + review_events * review.event_cost(costs)
        + review_good * review.non_event_cost(costs)
        + decline_events * costs.true_positive
        + decline_good * costs.false_positive
    )
    accepted = accept_events + accept_good
    review_share = (review_events + review_good) / total
    return pd.DataFrame(
        {
            "review_threshold": thresholds[r],
            "decline_threshold": thresholds[d],
            "accept_share": accepted / total,
            "review_share": review_share,
            "decline_share": (decline_events + decline_good) / total,
            "accepted_event_rate": np.where(
                accepted > 0, accept_events / np.maximum(accepted, 1), np.nan
            ),
            "expected_cost": cost,
            "cost_per_applicant": cost / total,
            "within_capacity": review_share <= review.capacity + 1e-12,
        }
    )


def band_policy_cost(
    y_true: np.ndarray,
    scores: np.ndarray,
    costs: CostMatrix,
    review: ReviewAssumptions,
    review_threshold: float,
    decline_threshold: float,
) -> dict[str, Any]:
    """Simulated cost of one three-action policy."""
    if not review_threshold <= decline_threshold:
        raise ValueError("thresholds must satisfy review <= decline")
    grid = band_policy_grid(
        y_true, scores, costs, review, np.array([review_threshold, decline_threshold])
    )
    match = grid[
        (grid["review_threshold"] == review_threshold)
        & (grid["decline_threshold"] == decline_threshold)
    ]
    return _band_row(match.iloc[0])


def optimal_band_policy(grid: pd.DataFrame) -> dict[str, Any]:
    """The cheapest threshold pair that fits the review capacity."""
    feasible = grid[grid["within_capacity"]]
    if feasible.empty:
        raise ValueError("no threshold pair fits the review capacity")
    return _band_row(feasible.loc[feasible["expected_cost"].idxmin()])


def _band_row(row: pd.Series) -> dict[str, Any]:
    return {
        "review_threshold": float(row["review_threshold"]),
        "decline_threshold": float(row["decline_threshold"]),
        "accept_share": float(row["accept_share"]),
        "review_share": float(row["review_share"]),
        "decline_share": float(row["decline_share"]),
        "accepted_event_rate": float(row["accepted_event_rate"]),
        "expected_cost": float(row["expected_cost"]),
        "cost_per_applicant": float(row["cost_per_applicant"]),
        "within_capacity": bool(row["within_capacity"]),
        "disclaimer": DISCLAIMER,
    }


def bootstrap_threshold_interval(
    y_true: np.ndarray,
    scores: np.ndarray,
    costs: CostMatrix,
    n_resamples: int = 300,
    alpha: float = 0.05,
    tolerance: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """How precisely the data pins down the cost-optimal threshold.

    Resamples applicants with replacement and re-optimises each time, giving a
    percentile interval for the optimum. ``near_optimal_*`` bound the thresholds
    whose cost on the full sample is within ``tolerance`` (relative) of the
    minimum: a wide range means the third decimal of the optimum is noise.
    """
    truth = np.asarray(y_true).ravel().astype(int)
    score = np.asarray(scores, dtype=float).ravel()
    sweep = threshold_sweep(truth, score, costs)
    minimum = float(sweep["expected_cost"].min())
    close = sweep.loc[sweep["expected_cost"] <= minimum * (1 + tolerance), "threshold"]

    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, truth.size, truth.size)
        resampled = threshold_sweep(truth[idx], score[idx], costs)
        draws[i] = float(resampled.loc[resampled["expected_cost"].idxmin(), "threshold"])
    return {
        "point": float(sweep.loc[sweep["expected_cost"].idxmin(), "threshold"]),
        "median": float(np.median(draws)),
        "ci_low": float(np.quantile(draws, alpha / 2)),
        "ci_high": float(np.quantile(draws, 1 - alpha / 2)),
        "n_resamples": n_resamples,
        "near_optimal_low": float(close.min()),
        "near_optimal_high": float(close.max()),
        "near_optimal_tolerance": tolerance,
    }
