"""SHAP-based global and local explanation for the calibrated champion.

Explanation happens on the **transformed** feature space the estimator actually
sees, because that is the only space in which SHAP values are additive and
therefore meaningful. Column names survive the transform, so the values are
still reported against recognisable feature names.

A note on calibration: SHAP explains the *raw* model output. When the platform
applies a calibrator on top, the contributions still explain the ranking exactly
and the probability monotonically - they do not decompose the calibrated
probability additively. That limitation is stated rather than papered over.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.explainability.reasons import reason_codes
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ShapExplainer:
    """Wraps a fitted pipeline and a SHAP explainer over its estimator step."""

    pipeline: Any
    explainer: Any
    feature_names: list[str]
    expected_value: float

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Run the preprocessing half of the pipeline only."""
        data = X
        for _name, step in self.pipeline.steps[:-1]:
            data = step.transform(data)
        return pd.DataFrame(data, columns=self.feature_names, index=X.index)

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """SHAP values in log-odds space; positive means "pushes risk up"."""
        transformed = self.transform(X)
        values = self.explainer.shap_values(transformed)
        if isinstance(values, list):  # older SHAP returns one array per class
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:  # (rows, features, classes)
            values = values[:, :, 1]
        return values

    def global_importance(self, X: pd.DataFrame, top_n: int = 30) -> pd.DataFrame:
        """Mean |SHAP| per feature - the standard global ranking."""
        values = self.shap_values(X)
        importance = np.abs(values).mean(axis=0)
        direction = np.sign((values * self.transform(X).to_numpy()).mean(axis=0))
        return (
            pd.DataFrame(
                {
                    "feature": self.feature_names,
                    "mean_abs_shap": importance,
                    "mean_shap": values.mean(axis=0),
                    "value_correlation_sign": direction,
                }
            )
            .sort_values("mean_abs_shap", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )

    def explain_row(self, X: pd.DataFrame, position: int, top_n: int = 5) -> dict[str, Any]:
        """Local explanation for one applicant, with deterministic reason codes."""
        single = X.iloc[[position]]
        values = self.shap_values(single)[0]
        transformed = self.transform(single).iloc[0]
        codes = reason_codes(values, transformed, top_n=top_n)
        return {
            "base_value": self.expected_value,
            "sum_of_contributions": float(values.sum()),
            "raw_score": float(self.pipeline.predict_proba(single)[0, 1]),
            **codes,
        }


def build_explainer(pipeline: Any, background: pd.DataFrame) -> ShapExplainer:
    """Create a TreeExplainer over the estimator at the end of ``pipeline``.

    ``background`` is only needed to recover the feature names and the expected
    value; TreeExplainer does not require a background sample for tree models.
    """
    import shap

    estimator = pipeline.steps[-1][1]
    data = background
    for _, step in pipeline.steps[:-1]:
        data = step.transform(data)
    names = [str(name) for name in getattr(data, "columns", range(data.shape[1]))]

    explainer = shap.TreeExplainer(estimator)
    expected = explainer.expected_value
    if isinstance(expected, list | np.ndarray):
        expected = float(np.asarray(expected).ravel()[-1])
    return ShapExplainer(
        pipeline=pipeline,
        explainer=explainer,
        feature_names=names,
        expected_value=float(expected),
    )
