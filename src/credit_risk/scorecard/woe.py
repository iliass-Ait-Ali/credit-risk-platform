"""Phase 8 - a genuine credit scorecard challenger.

The classical pipeline, implemented rather than imported so every formula is
visible and testable:

    binning -> WoE -> IV -> feature filtering -> logistic regression
            -> log odds -> points

Mathematics
-----------
For a bin *i* with ``good_i`` non-events and ``bad_i`` events::

    WoE_i = ln( (good_i / Good) / (bad_i / Bad) )
    IV    = sum_i ( good_i/Good - bad_i/Bad ) * WoE_i

A **positive WoE means lower risk** (the bin holds proportionally more goods).
That sign convention is arbitrary but must be stated, because the opposite
convention is equally common and silently flips every coefficient.

Scaling from log-odds to points, with PDO ("points to double the odds")::

    factor = PDO / ln(2)
    offset = base_score - factor * ln(base_odds)
    score  = offset + factor * ln(odds)

so that a doubling of the good:bad odds always adds exactly ``PDO`` points.

Missing values get their own bin: in credit data a missing bureau field is
usually informative, and folding it into a numeric bin destroys that signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

MISSING_LABEL = "MISSING"
LAPLACE = 0.5  # smoothing so an all-good or all-bad bin does not produce +/-inf


@dataclass(frozen=True)
class Bin:
    """One bin of one feature, with its WoE and event statistics."""

    label: str
    lower: float | None
    upper: float | None
    categories: tuple[str, ...] | None
    count: int
    events: int
    non_events: int
    event_rate: float
    woe: float
    iv_contribution: float

    def contains(self, value: Any) -> bool:
        if self.categories is not None:
            return value in self.categories
        if pd.isna(value):
            return self.label == MISSING_LABEL
        if self.lower is None or self.upper is None:
            return False
        return self.lower <= float(value) < self.upper

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin": self.label,
            "lower": self.lower,
            "upper": self.upper,
            "categories": list(self.categories) if self.categories else None,
            "count": self.count,
            "events": self.events,
            "non_events": self.non_events,
            "event_rate": self.event_rate,
            "woe": self.woe,
            "iv_contribution": self.iv_contribution,
        }


@dataclass(frozen=True)
class FeatureBinning:
    """All bins of one feature plus its information value."""

    feature: str
    kind: str
    bins: tuple[Bin, ...]
    iv: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def strength(self) -> str:
        """Conventional IV interpretation bands (Siddiqi)."""
        if self.iv < 0.02:
            return "unpredictive"
        if self.iv < 0.10:
            return "weak"
        if self.iv < 0.30:
            return "medium"
        if self.iv < 0.50:
            return "strong"
        return "suspiciously strong"

    def transform(self, values: pd.Series) -> np.ndarray:
        """Map raw values to their bin's WoE."""
        out = np.zeros(len(values), dtype=float)
        assigned = np.zeros(len(values), dtype=bool)
        raw = values.to_numpy(dtype=object)
        for b in self.bins:
            if b.label == MISSING_LABEL:
                mask = pd.isna(values).to_numpy()
            elif b.categories is not None:
                mask = np.isin(raw, np.asarray(b.categories, dtype=object))
            else:
                numeric = pd.to_numeric(values, errors="coerce").to_numpy()
                mask = (numeric >= b.lower) & (numeric < b.upper)
            mask = mask & ~assigned
            out[mask] = b.woe
            assigned |= mask
        # Anything unmatched (an unseen category) gets WoE 0: neutral, not a guess.
        return out

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([b.to_dict() for b in self.bins]).assign(
            feature=self.feature, iv=self.iv
        )


def _woe_and_iv(events: np.ndarray, non_events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total_events = events.sum()
    total_non_events = non_events.sum()
    if total_events == 0 or total_non_events == 0:
        raise ValueError("both classes must be present to compute WoE")
    good_share = (non_events + LAPLACE) / (total_non_events + LAPLACE * len(non_events))
    bad_share = (events + LAPLACE) / (total_events + LAPLACE * len(events))
    woe = np.log(good_share / bad_share)
    iv = (good_share - bad_share) * woe
    return woe, iv


def bin_numeric(
    values: pd.Series, y: np.ndarray, feature: str, n_bins: int = 10, min_share: float = 0.02
) -> FeatureBinning:
    """Quantile binning with a dedicated missing bin.

    Quantile edges rather than equal width: credit features are heavily skewed,
    and equal-width bins would put almost every applicant in one bin.
    """
    numeric = pd.to_numeric(values, errors="coerce")
    missing_mask = numeric.isna().to_numpy()
    present = numeric[~missing_mask]
    y_present = y[~missing_mask]

    bins: list[Bin] = []
    counts_events: list[int] = []
    counts_non_events: list[int] = []
    specs: list[tuple[str, float | None, float | None, tuple[str, ...] | None]] = []

    if len(present) and present.nunique() > 1:
        quantiles = np.unique(
            np.nanquantile(present.to_numpy(dtype=float), np.linspace(0, 1, n_bins + 1))
        )
        edges = list(np.concatenate([[-np.inf], quantiles[1:-1], [np.inf]]))
        index = np.digitize(present.to_numpy(dtype=float), np.asarray(edges[1:-1]), right=False)

        counts: list[int] = [int((index == b).sum()) for b in range(len(edges) - 1)]
        events: list[int] = [
            int(y_present[index == b].sum()) for b in range(len(edges) - 1)
        ]

        # Merge undersized bins into their right-hand neighbour rather than
        # dropping them: dropping would leave a gap in the numeric range, and a
        # value falling in that gap would silently receive a neutral WoE of 0.
        minimum = max(1, int(min_share * len(values)))
        b = 0
        while len(counts) > 1 and b < len(counts):
            if counts[b] >= minimum:
                b += 1
                continue
            merge_into = b + 1 if b + 1 < len(counts) else b - 1
            low, high = min(b, merge_into), max(b, merge_into)
            counts[low] = counts[low] + counts[high]
            events[low] = events[low] + events[high]
            del counts[high], events[high], edges[high]
            b = max(low - 1, 0)

        for b in range(len(counts)):
            label = f"[{edges[b]:.4g}, {edges[b + 1]:.4g})"
            specs.append((label, float(edges[b]), float(edges[b + 1]), None))
            counts_events.append(events[b])
            counts_non_events.append(counts[b] - events[b])

    if missing_mask.any():
        specs.append((MISSING_LABEL, None, None, None))
        counts_events.append(int(y[missing_mask].sum()))
        counts_non_events.append(int(missing_mask.sum() - y[missing_mask].sum()))

    if not specs:
        raise ValueError(f"{feature}: no usable bins")

    event_counts = np.asarray(counts_events, dtype=float)
    non_event_counts = np.asarray(counts_non_events, dtype=float)
    woe, iv = _woe_and_iv(event_counts, non_event_counts)

    for i, (label, lower, upper, categories) in enumerate(specs):
        count = int(event_counts[i] + non_event_counts[i])
        bins.append(
            Bin(
                label=label,
                lower=lower,
                upper=upper,
                categories=categories,
                count=count,
                events=int(event_counts[i]),
                non_events=int(non_event_counts[i]),
                event_rate=float(event_counts[i] / count) if count else float("nan"),
                woe=float(woe[i]),
                iv_contribution=float(iv[i]),
            )
        )
    return FeatureBinning(
        feature=feature, kind="numeric", bins=tuple(bins), iv=float(iv.sum())
    )


def bin_categorical(
    values: pd.Series, y: np.ndarray, feature: str, min_share: float = 0.01
) -> FeatureBinning:
    """One bin per category; rare levels pooled into OTHER, missing kept apart."""
    series = values.astype(object)
    counts = series.value_counts(dropna=True)
    frequent = set(counts[counts >= max(1, int(min_share * len(series)))].index)
    rare = set(counts.index) - frequent

    specs: list[tuple[str, tuple[str, ...] | None]] = [
        (str(level), (level,)) for level in sorted(frequent, key=str)
    ]
    if rare:
        specs.append(("OTHER", tuple(sorted(map(str, rare)))))
    if series.isna().any():
        specs.append((MISSING_LABEL, None))

    counts_events: list[int] = []
    counts_non_events: list[int] = []
    for label, categories in specs:
        mask = series.isna().to_numpy() if label == MISSING_LABEL else np.isin(
            series.to_numpy(dtype=object), np.asarray(categories, dtype=object)
        )
        count = int(mask.sum())
        counts_events.append(int(y[mask].sum()))
        counts_non_events.append(count - int(y[mask].sum()))

    events = np.asarray(counts_events, dtype=float)
    non_events = np.asarray(counts_non_events, dtype=float)
    woe, iv = _woe_and_iv(events, non_events)

    bins = []
    for i, (label, categories) in enumerate(specs):
        count = int(events[i] + non_events[i])
        bins.append(
            Bin(
                label=label,
                lower=None,
                upper=None,
                categories=categories,
                count=count,
                events=int(events[i]),
                non_events=int(non_events[i]),
                event_rate=float(events[i] / count) if count else float("nan"),
                woe=float(woe[i]),
                iv_contribution=float(iv[i]),
            )
        )
    return FeatureBinning(
        feature=feature, kind="categorical", bins=tuple(bins), iv=float(iv.sum())
    )


@dataclass(frozen=True)
class ScoreScaling:
    """Points-to-log-odds scaling.

    ``pdo`` points always double the good:bad odds, by construction.
    """

    base_score: float = 600.0
    base_odds: float = 50.0
    pdo: float = 20.0

    @property
    def factor(self) -> float:
        return self.pdo / math.log(2)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * math.log(self.base_odds)

    def to_points(self, log_odds_good: np.ndarray | float) -> np.ndarray:
        return self.offset + self.factor * np.asarray(log_odds_good, dtype=float)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_score": self.base_score,
            "base_odds": self.base_odds,
            "pdo": self.pdo,
            "factor": self.factor,
            "offset": self.offset,
            "formula": "score = offset + factor * ln(good:bad odds)",
        }
