"""Grouping SHAP importance by data source."""

from __future__ import annotations

import pandas as pd
import pytest
from credit_risk.explainability.groups import (
    APPLICATION_DERIVED,
    APPLICATION_RAW,
    EXTERNAL_SCORES,
    feature_group,
    group_importance,
)
from credit_risk.features.application import APPLICATION_FEATURES
from credit_risk.features.gold import history_indicator
from credit_risk.features.specs import SILVER_BLOCKS


def test_external_scores_include_raw_and_derived():
    for name in ("EXT_SOURCE_1", "EXT_SOURCE_3", "EXT_SOURCE_MEAN", "EXT_SOURCE_COUNT"):
        assert feature_group(name) == EXTERNAL_SCORES


def test_history_features_and_indicators_map_to_their_block():
    block = SILVER_BLOCKS[0]
    expected = f"history_{block.name.lower()}"
    assert feature_group(block.kept[0].name) == expected
    assert feature_group(history_indicator(block.name)) == expected


def test_application_features():
    derived = next(f.name for f in APPLICATION_FEATURES if not f.name.startswith("EXT_SOURCE"))
    assert feature_group(derived) == APPLICATION_DERIVED
    assert feature_group("AMT_INCOME_TOTAL") == APPLICATION_RAW


def test_shares_sum_to_one_and_sort_descending():
    importance = pd.DataFrame(
        {
            "feature": ["EXT_SOURCE_MEAN", "EXT_SOURCE_1", "AMT_INCOME_TOTAL"],
            "mean_abs_shap": [0.3, 0.1, 0.1],
        }
    )
    table = group_importance(importance)
    assert table["share"].sum() == pytest.approx(1.0)
    assert table.iloc[0]["group"] == EXTERNAL_SCORES
    assert table.iloc[0]["features"] == 2
    assert table.iloc[0]["share"] == pytest.approx(0.8)
