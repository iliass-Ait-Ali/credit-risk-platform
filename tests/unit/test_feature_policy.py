from __future__ import annotations

import pandas as pd
from credit_risk.features.policy import fairness_frame, load_feature_policy, serving_frame
from credit_risk.pipelines.preprocessing import infer_layout


def test_sensitive_for_demo_fields_are_not_serving_features():
    policy = load_feature_policy()
    frame = pd.DataFrame(
        {
            "SK_ID_CURR": [1],
            "TARGET": [0],
            "CODE_GENDER": ["F"],
            "DAYS_BIRTH": [-12000],
            "AGE_YEARS": [32.8],
            "NAME_FAMILY_STATUS": ["Married"],
            "AMT_CREDIT": [100000.0],
        }
    )
    layout = infer_layout(frame)
    assert not set(policy.serving_exclusions) & set(layout.all_columns)
    assert list(serving_frame(frame).columns) == ["SK_ID_CURR", "TARGET", "AMT_CREDIT"]


def test_fairness_frame_is_separate_from_serving_frame():
    frame = pd.DataFrame(
        {"SK_ID_CURR": [1], "TARGET": [0], "CODE_GENDER": ["F"], "AMT_CREDIT": [1.0]}
    )
    assert "CODE_GENDER" in fairness_frame(frame)
    assert "AMT_CREDIT" not in fairness_frame(frame)
