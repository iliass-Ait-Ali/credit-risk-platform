"""Roll per-feature importance up to the data source each feature comes from.

A top-30 ranking cannot answer "how much of the model rests on X?", because the
other 199 features are cut off. Grouping the full importance vector by source can:
the opaque external scores, each relational history table, the engineered
application ratios, and the raw application form.
"""

from __future__ import annotations

import pandas as pd
from credit_risk.features.application import APPLICATION_FEATURES
from credit_risk.features.gold import history_indicator
from credit_risk.features.specs import SILVER_BLOCKS

EXTERNAL_SCORES = "external_scores"
APPLICATION_DERIVED = "application_derived"
APPLICATION_RAW = "application_raw"


def feature_group(name: str) -> str:
    """The source group of one model input."""
    if name.startswith("EXT_SOURCE"):
        return EXTERNAL_SCORES
    for block in SILVER_BLOCKS:
        if name == history_indicator(block.name) or name in {f.name for f in block.kept}:
            return f"history_{block.name.lower()}"
    if name in {feature.name for feature in APPLICATION_FEATURES}:
        return APPLICATION_DERIVED
    return APPLICATION_RAW


def group_importance(importance: pd.DataFrame) -> pd.DataFrame:
    """Sum mean |SHAP| by source group, with each group's share of the total.

    ``importance`` must hold the **full** vector (one row per model input);
    shares computed from a truncated ranking would overstate every group in it.
    """
    frame = importance.assign(group=importance["feature"].map(feature_group))
    total = float(frame["mean_abs_shap"].sum())
    table = (
        frame.groupby("group")
        .agg(features=("feature", "size"), mean_abs_shap=("mean_abs_shap", "sum"))
        .reset_index()
    )
    table["share"] = table["mean_abs_shap"] / total if total else float("nan")
    return table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
