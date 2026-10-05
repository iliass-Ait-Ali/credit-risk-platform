"""Phase 14 - subgroup performance analysis.

This module computes subgroup metrics. It does **not** decide whether a model is
fair, and no output of this project will ever say "the model is fair":

- the dataset carries an incomplete and jurisdiction-specific set of protected
  attributes;
- fairness criteria are mutually incompatible in general (a model cannot satisfy
  equalised odds and calibration simultaneously when base rates differ);
- disparate-impact analysis needs business-necessity context this data lacks.

What it *can* do is measure, publish, and flag - with group sizes attached to
every number, because a 40-row subgroup's AUC is noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from credit_risk.models.metrics import evaluate_scores
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

#: Below this, subgroup metrics are reported but marked unreliable.
MIN_RELIABLE_GROUP = 500

DISCLAIMER = (
    "Subgroup measurement only. This is not a fairness certification, and no "
    "conclusion of legal compliance may be drawn from these statistics alone."
)


@dataclass(frozen=True)
class SubgroupDefinition:
    """How one protected-attribute proxy is derived from the gold table."""

    name: str
    column: str
    kind: str
    bins: tuple[float, ...] | None = None
    labels: tuple[str, ...] | None = None
    note: str = ""

    def assign(self, frame: pd.DataFrame) -> pd.Series:
        if self.column not in frame.columns:
            raise KeyError(f"{self.column} not present")
        series = frame[self.column]
        if self.kind == "categorical":
            return series.astype(object).fillna("MISSING").astype(str)
        if self.kind == "binned":
            if self.bins is None or self.labels is None:
                raise ValueError(f"{self.name}: binned attribute needs bins and labels")
            return pd.cut(
                series, bins=list(self.bins), labels=list(self.labels), right=False
            ).astype(object).fillna("MISSING")
        if self.kind == "median_split":
            median = series.median()
            return np.where(series <= median, "at_or_below_median", "above_median")
        raise ValueError(f"unknown subgroup kind {self.kind!r}")


SUBGROUPS: tuple[SubgroupDefinition, ...] = (
    SubgroupDefinition(
        name="gender",
        column="CODE_GENDER",
        kind="categorical",
        note="direct protected attribute in most jurisdictions",
    ),
    SubgroupDefinition(
        name="age_band",
        column="AGE_YEARS",
        kind="binned",
        bins=(0, 30, 45, 60, 200),
        labels=("under_30", "30_to_45", "45_to_60", "60_plus"),
        note="age is protected in many jurisdictions",
    ),
    SubgroupDefinition(
        name="education",
        column="NAME_EDUCATION_TYPE",
        kind="categorical",
        note="socio-economic proxy, often correlated with protected attributes",
    ),
    SubgroupDefinition(
        name="family_status",
        column="NAME_FAMILY_STATUS",
        kind="categorical",
        note="protected in several jurisdictions",
    ),
    SubgroupDefinition(
        name="income_band",
        column="AMT_INCOME_TOTAL",
        kind="median_split",
        note="not protected, but a standard disparate-impact proxy",
    ),
    SubgroupDefinition(
        name="region_rating",
        column="REGION_RATING_CLIENT",
        kind="categorical",
        note="geography can proxy for ethnicity; a classic redlining vector",
    ),
)


def subgroup_metrics(
    frame: pd.DataFrame,
    y_true: np.ndarray,
    risk: np.ndarray,
    threshold: float,
    definitions: tuple[SubgroupDefinition, ...] = SUBGROUPS,
) -> pd.DataFrame:
    """Per-group performance, calibration and simulated flag rate."""
    rows: list[dict[str, Any]] = []
    truth = np.asarray(y_true).ravel()
    scores = np.asarray(risk, dtype=float).ravel()
    overall_flag = float((scores >= threshold).mean())
    rng = np.random.default_rng(42)

    for definition in definitions:
        try:
            assignment = pd.Series(definition.assign(frame), index=frame.index)
        except KeyError:
            logger.warning("subgroup %s skipped: %s missing", definition.name, definition.column)
            continue

        for level, mask in assignment.groupby(assignment).groups.items():
            index = frame.index.get_indexer(mask)
            n = len(index)
            group_truth = truth[index]
            group_scores = scores[index]
            flagged = group_scores >= threshold
            # For a binary flag, the non-parametric bootstrap count follows the
            # same Binomial(n, observed_rate) distribution without allocating a
            # 500-by-n index matrix for large groups.
            flag_samples = rng.binomial(n, float(flagged.mean()), size=500) / n

            row: dict[str, Any] = {
                "attribute": definition.name,
                "group": str(level),
                "n": n,
                "share_of_population": n / len(frame),
                "event_rate": float(group_truth.mean()) if n else float("nan"),
                "mean_predicted_risk": float(group_scores.mean()) if n else float("nan"),
                "flag_rate": float(flagged.mean()) if n else float("nan"),
                "flag_rate_ci_low": float(np.quantile(flag_samples, 0.025)),
                "flag_rate_ci_high": float(np.quantile(flag_samples, 0.975)),
                "flag_rate_ratio": (float(flagged.mean()) / overall_flag)
                if overall_flag
                else float("nan"),
                "reliable": n >= MIN_RELIABLE_GROUP and len(set(group_truth.tolist())) == 2,
                "warning": (
                    "minimum group size not met; interpret as unstable"
                    if n < MIN_RELIABLE_GROUP
                    else ""
                ),
            }
            if row["reliable"]:
                report = evaluate_scores(
                    group_truth, group_scores, dataset=str(level), threshold=threshold
                )
                row.update(
                    {
                        "roc_auc": report.roc_auc,
                        "brier": report.brier,
                        "calibration_bias": report.calibration_bias,
                        "tpr": report.recall,
                        "fpr": 1 - report.specificity,
                        "precision": report.precision,
                    }
                )
            else:
                row.update(
                    {
                        key: float("nan")
                        for key in (
                            "roc_auc",
                            "brier",
                            "calibration_bias",
                            "tpr",
                            "fpr",
                            "precision",
                        )
                    }
                )
            rows.append(row)

    return pd.DataFrame(rows)


def disparity_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Widest gap within each attribute, over reliable groups only.

    ``flag_rate_ratio_min`` is the four-fifths ("80%") rule statistic: a ratio
    below 0.8 between the least- and most-flagged group is the conventional
    screening trigger in US employment law. It is reported as a *flag*, not a
    verdict - the rule is a screen, not a finding, and its applicability to
    credit in any given jurisdiction is a legal question.
    """
    rows: list[dict[str, Any]] = []
    for attribute, part in metrics.groupby("attribute"):
        reliable = part[part["reliable"]]
        if len(reliable) < 2:
            continue
        selection = reliable["flag_rate"]
        rows.append(
            {
                "attribute": attribute,
                "groups_compared": len(reliable),
                "flag_rate_min": float(selection.min()),
                "flag_rate_max": float(selection.max()),
                "flag_rate_gap": float(selection.max() - selection.min()),
                "four_fifths_ratio": float(selection.min() / selection.max())
                if selection.max()
                else float("nan"),
                "passes_four_fifths_screen": bool(
                    selection.max() and selection.min() / selection.max() >= 0.8
                ),
                "tpr_gap": float(reliable["tpr"].max() - reliable["tpr"].min()),
                "fpr_gap": float(reliable["fpr"].max() - reliable["fpr"].min()),
                "auc_gap": float(reliable["roc_auc"].max() - reliable["roc_auc"].min()),
                "event_rate_gap": float(
                    reliable["event_rate"].max() - reliable["event_rate"].min()
                ),
            }
        )
    if not rows:
        return pd.DataFrame(rows)
    return pd.DataFrame(rows).sort_values("flag_rate_gap", ascending=False)
