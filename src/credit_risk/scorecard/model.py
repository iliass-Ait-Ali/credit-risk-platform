"""The fitted scorecard: WoE transform + logistic regression + point scaling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from credit_risk.scorecard.woe import (
    FeatureBinning,
    ScoreScaling,
    bin_categorical,
    bin_numeric,
)
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_MIN_IV = 0.02
DEFAULT_MAX_FEATURES = 20


@dataclass
class Scorecard:
    """A complete, inspectable scorecard.

    Everything a reviewer needs to reproduce a score by hand is here: the bins,
    their WoE, the coefficients and the scaling constants.
    """

    binnings: dict[str, FeatureBinning]
    coefficients: dict[str, float]
    intercept: float
    scaling: ScoreScaling
    selected: tuple[str, ...]
    iv_table: pd.DataFrame

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {name: self.binnings[name].transform(X[name]) for name in self.selected},
            index=X.index,
        )

    def log_odds_bad(self, X: pd.DataFrame) -> np.ndarray:
        woe = self.transform(X)
        contributions = np.zeros(len(X), dtype=float)
        for name in self.selected:
            contributions += woe[name].to_numpy() * self.coefficients[name]
        return self.intercept + contributions

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-self.log_odds_bad(X)))
        return np.column_stack([1 - p, p])

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(X)[:, 1]

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Traditional points. Higher points = lower risk."""
        return self.scaling.to_points(-self.log_odds_bad(X))

    def explain(self, row: pd.Series) -> list[dict[str, Any]]:
        """Per-feature point contribution for one applicant.

        This is why a scorecard survives in regulated lending: the explanation is
        the model, not a post-hoc approximation of it.
        """
        rows: list[dict[str, Any]] = []
        for name in self.selected:
            binning = self.binnings[name]
            value = row.get(name)
            woe = float(binning.transform(pd.Series([value]))[0])
            coefficient = self.coefficients[name]
            rows.append(
                {
                    "feature": name,
                    "value": value,
                    "bin": next(
                        (b.label for b in binning.bins if b.contains(value)), "UNSEEN"
                    ),
                    "woe": woe,
                    "coefficient": coefficient,
                    "points": -woe * coefficient * self.scaling.factor,
                }
            )
        return sorted(rows, key=lambda entry: entry["points"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_features": list(self.selected),
            "intercept": self.intercept,
            "coefficients": self.coefficients,
            "scaling": self.scaling.to_dict(),
            "iv_table": self.iv_table.to_dict(orient="records"),
        }


def fit_scorecard(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    scaling: ScoreScaling | None = None,
    min_iv: float = DEFAULT_MIN_IV,
    max_features: int = DEFAULT_MAX_FEATURES,
    max_correlation: float = 0.7,
    seed: int = 42,
) -> Scorecard:
    """Bin every feature, filter by IV and correlation, fit logistic regression.

    Binning and selection both happen on the data passed in - so pass the
    training split, never the full table. Doing otherwise is precisely the
    pre-split leakage that V0 shipped.
    """
    binnings: dict[str, FeatureBinning] = {}
    for column in X.columns:
        series = X[column]
        try:
            if series.dtype == object or isinstance(series.dtype, pd.CategoricalDtype):
                binnings[column] = bin_categorical(series, y, column)
            else:
                binnings[column] = bin_numeric(series, y, column)
        except ValueError as error:
            logger.debug("skipping %s: %s", column, error)

    iv_table = (
        pd.DataFrame(
            [
                {
                    "feature": name,
                    "kind": binning.kind,
                    "iv": binning.iv,
                    "strength": binning.strength,
                    "n_bins": len(binning.bins),
                }
                for name, binning in binnings.items()
            ]
        )
        .sort_values("iv", ascending=False)
        .reset_index(drop=True)
    )

    ranked = [
        name
        for name in iv_table.loc[iv_table["iv"] >= min_iv, "feature"]
        if name in binnings
    ]

    # Greedy decorrelation on the WoE-transformed features: a scorecard with two
    # near-duplicate rows is unstable and impossible to explain coherently.
    selected: list[str] = []
    transformed: dict[str, np.ndarray] = {}
    for name in ranked:
        if len(selected) >= max_features:
            break
        candidate = binnings[name].transform(X[name])
        if np.std(candidate) == 0:
            continue
        if any(
            abs(np.corrcoef(candidate, transformed[chosen])[0, 1]) > max_correlation
            for chosen in selected
        ):
            continue
        selected.append(name)
        transformed[name] = candidate

    if not selected:
        raise ValueError("no feature survived IV filtering")

    design = np.column_stack([transformed[name] for name in selected])
    model = LogisticRegression(max_iter=1000, random_state=seed)
    model.fit(design, y)

    return Scorecard(
        binnings=binnings,
        coefficients={
            name: float(coefficient)
            for name, coefficient in zip(selected, model.coef_[0], strict=True)
        },
        intercept=float(model.intercept_[0]),
        scaling=scaling or ScoreScaling(),
        selected=tuple(selected),
        iv_table=iv_table,
    )
