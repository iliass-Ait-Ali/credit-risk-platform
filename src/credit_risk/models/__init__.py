"""Model-side building blocks: the canonical metric suite lives here."""

from credit_risk.models.metrics import (
    ClassificationReport,
    bootstrap_auc_ci,
    calibration_summary,
    evaluate_scores,
    ks_statistic,
    lift_table,
    paired_auc_difference_ci,
)

__all__ = [
    "ClassificationReport",
    "bootstrap_auc_ci",
    "calibration_summary",
    "evaluate_scores",
    "ks_statistic",
    "lift_table",
    "paired_auc_difference_ci",
]
