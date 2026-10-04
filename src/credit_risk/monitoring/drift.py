"""Phases 25/26 - drift detection and controlled drift simulation.

This platform has no production traffic, so there is no observed drift to
report - and inventing some would be fabrication. What it can do honestly is:

1. implement real drift statistics (PSI, score drift, data quality);
2. inject **deliberate, labelled** perturbations into held-out data;
3. show that the monitoring detects them.

Every output of this module is labelled ``DRIFT SIMULATION``. None of it is, or
may be presented as, observed production drift.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

SIMULATION_LABEL = "DRIFT SIMULATION - synthetic perturbation, not observed production drift"

#: Conventional PSI interpretation thresholds.
PSI_STABLE = 0.10
PSI_SHIFT = 0.25


def population_stability_index(
    reference: np.ndarray, current: np.ndarray, n_bins: int = 10, epsilon: float = 1e-6
) -> float:
    """PSI between a reference and a current distribution.

    ``PSI = sum_i (current_i - reference_i) * ln(current_i / reference_i)`` over
    bins fixed by the *reference* quantiles - fixing them on the reference is the
    whole point, since bins recomputed per period would move with the drift and
    hide it.

    Conventional reading: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 major.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if ref.size == 0 or cur.size == 0:
        return float("nan")

    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    inner = edges[1:-1]
    ref_counts = np.bincount(np.digitize(ref, inner), minlength=len(inner) + 1)
    cur_counts = np.bincount(np.digitize(cur, inner), minlength=len(inner) + 1)

    ref_share = np.maximum(ref_counts / ref_counts.sum(), epsilon)
    cur_share = np.maximum(cur_counts / cur_counts.sum(), epsilon)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi_verdict(psi: float) -> str:
    if np.isnan(psi):
        return "UNKNOWN"
    if psi < PSI_STABLE:
        return "STABLE"
    if psi < PSI_SHIFT:
        return "MODERATE"
    return "MAJOR"


def feature_drift(
    reference: pd.DataFrame, current: pd.DataFrame, features: list[str] | None = None
) -> pd.DataFrame:
    """PSI per numeric feature, plus the change in missingness."""
    columns = features or [
        column
        for column in reference.columns
        if pd.api.types.is_numeric_dtype(reference[column])
    ]
    rows: list[dict[str, Any]] = []
    for column in columns:
        if column not in current.columns:
            continue
        psi = population_stability_index(
            reference[column].to_numpy(dtype=float),
            current[column].to_numpy(dtype=float),
        )
        rows.append(
            {
                "feature": column,
                "psi": psi,
                "verdict": psi_verdict(psi),
                "reference_mean": float(reference[column].mean()),
                "current_mean": float(current[column].mean()),
                "reference_null_share": float(reference[column].isna().mean()),
                "current_null_share": float(current[column].isna().mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def categorical_psi(
    reference: pd.Series, current: pd.Series, epsilon: float = 1e-6
) -> float:
    """PSI over category proportions, with the reference categories fixed.

    Numeric PSI cannot see a categorical shift, and a categorical shift is a
    perfectly ordinary production failure - an upstream system starts emitting a
    new code, or the applicant mix moves. The drift simulation caught exactly
    this gap: a perturbation that reclassified 30% of applicants into a
    different education band went completely undetected until this existed.

    Categories present only in ``current`` are pooled into an explicit unseen
    bucket rather than dropped, because a brand-new category is the most
    alarming kind of categorical drift.
    """
    ref = reference.astype(object).fillna("__MISSING__")
    cur = current.astype(object).fillna("__MISSING__")
    if ref.empty or cur.empty:
        return float("nan")

    levels = list(dict.fromkeys(ref.tolist()))
    known = set(levels)
    ref_share = ref.value_counts(normalize=True)
    cur_share = cur.value_counts(normalize=True)

    unseen = float(
        sum(value for level, value in cur_share.items() if level not in known)
    )
    ref_values = np.array(
        [max(float(ref_share.get(level, 0.0)), epsilon) for level in levels] + [epsilon]
    )
    cur_values = np.array(
        [max(float(cur_share.get(level, 0.0)), epsilon) for level in levels]
        + [max(unseen, epsilon)]
    )
    return float(np.sum((cur_values - ref_values) * np.log(cur_values / ref_values)))


def categorical_drift(
    reference: pd.DataFrame, current: pd.DataFrame, features: list[str] | None = None
) -> pd.DataFrame:
    """PSI per categorical feature, plus any category unseen in the reference."""
    columns = features or [
        column
        for column in reference.columns
        if reference[column].dtype == object
        or isinstance(reference[column].dtype, pd.CategoricalDtype)
    ]
    rows: list[dict[str, Any]] = []
    for column in columns:
        if column not in current.columns:
            continue
        psi = categorical_psi(reference[column], current[column])
        known = set(reference[column].dropna().astype(object).unique())
        seen = set(current[column].dropna().astype(object).unique())
        rows.append(
            {
                "feature": column,
                "psi": psi,
                "verdict": psi_verdict(psi),
                "reference_levels": len(known),
                "current_levels": len(seen),
                "unseen_levels": sorted(str(level) for level in seen - known)[:5],
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def data_quality(reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, Any]:
    """Schema and missingness checks that do not need labels."""
    missing_columns = sorted(set(reference.columns) - set(current.columns))
    new_columns = sorted(set(current.columns) - set(reference.columns))
    null_delta = {
        column: float(current[column].isna().mean() - reference[column].isna().mean())
        for column in reference.columns
        if column in current.columns
    }
    worst = sorted(null_delta.items(), key=lambda item: -abs(item[1]))[:10]
    return {
        "rows": int(len(current)),
        "missing_columns": missing_columns,
        "unexpected_columns": new_columns,
        "schema_intact": not missing_columns,
        "largest_missingness_changes": [
            {"feature": name, "null_share_delta": delta} for name, delta in worst
        ],
    }


def score_drift(reference_scores: np.ndarray, current_scores: np.ndarray) -> dict[str, Any]:
    """Drift in the model's own output - the signal that needs no labels."""
    psi = population_stability_index(reference_scores, current_scores)
    return {
        "psi": psi,
        "verdict": psi_verdict(psi),
        "reference_mean": float(np.mean(reference_scores)),
        "current_mean": float(np.mean(current_scores)),
        "mean_shift": float(np.mean(current_scores) - np.mean(reference_scores)),
        "reference_p95": float(np.quantile(reference_scores, 0.95)),
        "current_p95": float(np.quantile(current_scores, 0.95)),
    }


# --------------------------------------------------------------------------
# Controlled perturbations (Phase 26)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Perturbation:
    """One deliberate, labelled distortion of a held-out sample."""

    name: str
    description: str
    apply: Callable[[pd.DataFrame, np.random.Generator], pd.DataFrame]
    expectation: str


def _shift_income(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    out["AMT_INCOME_TOTAL"] = out["AMT_INCOME_TOTAL"] * 0.7
    return out


def _inflate_credit(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    out["AMT_CREDIT"] = out["AMT_CREDIT"] * 1.4
    return out


def _increase_missingness(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    mask = rng.random(len(out)) < 0.35
    out.loc[mask, "EXT_SOURCE_2"] = np.nan
    out.loc[mask, "EXT_SOURCE_3"] = np.nan
    return out


def _degrade_external_score(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    out["EXT_SOURCE_2"] = np.clip(out["EXT_SOURCE_2"] - 0.15, 0, 1)
    return out


def _shift_categories(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    mask = rng.random(len(out)) < 0.30
    out.loc[mask, "NAME_EDUCATION_TYPE"] = "Lower secondary"
    return out


PERTURBATIONS: tuple[Perturbation, ...] = (
    Perturbation(
        name="income_shock",
        description="all declared incomes fall 30% (recession-like)",
        apply=_shift_income,
        expectation="income PSI major; derived ratios and score distribution shift",
    ),
    Perturbation(
        name="credit_inflation",
        description="requested credit amounts rise 40%",
        apply=_inflate_credit,
        expectation="credit PSI major; affordability ratios worsen; scores rise",
    ),
    Perturbation(
        name="missingness_surge",
        description="an upstream feed fails: 35% of external scores go missing",
        apply=_increase_missingness,
        expectation="missingness delta detected without any distribution shift in the values",
    ),
    Perturbation(
        name="external_score_degradation",
        description="the external bureau recalibrates and every score drops 0.15",
        apply=_degrade_external_score,
        expectation="the strongest driver shifts; score drift should be the largest of all",
    ),
    Perturbation(
        name="population_mix_change",
        description="30% of applicants reclassified to the lowest education band",
        apply=_shift_categories,
        expectation="categorical mix change; modest score drift",
    ),
)
