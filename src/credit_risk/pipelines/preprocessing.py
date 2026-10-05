"""Phase 4 - the reusable, leakage-safe preprocessing pipeline.

Everything V0 did inside notebook cells - imputation, categorical encoding,
scaling - happens here inside a fitted scikit-learn ``Pipeline``. Two properties
follow that V0 could not offer:

1. **No pre-split leakage.** Every statistic (medians, category maps, scaling
   parameters) is learned in ``fit`` and applied in ``transform``. Fitting on
   the training split alone is therefore the default, not an act of discipline.
2. **A real inference contract.** The fitted object is persisted whole, so a raw
   applicant row can be scored without re-running any notebook.

Two flavours are provided because the model families need different things:
``tree`` keeps NaNs and ordinal codes (LightGBM/XGBoost/CatBoost handle both),
``linear`` imputes, one-hot encodes and scales (logistic regression cannot).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from credit_risk.features.policy import load_feature_policy
from credit_risk.utils.dtypes import is_text_dtype
from credit_risk.utils.logging import get_logger
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

logger = get_logger(__name__)

PipelineKind = Literal["tree", "linear"]

#: Never features: identifiers and the label itself.
EXCLUDED_COLUMNS: tuple[str, ...] = (
    "SK_ID_CURR",
    "TARGET",
    *load_feature_policy().serving_exclusions,
)


@dataclass(frozen=True)
class FeatureLayout:
    """Which columns the pipeline consumes, and how."""

    numeric: tuple[str, ...]
    categorical: tuple[str, ...]

    @property
    def all_columns(self) -> tuple[str, ...]:
        return self.numeric + self.categorical

    def to_dict(self) -> dict[str, Any]:
        return {
            "numeric": list(self.numeric),
            "categorical": list(self.categorical),
            "n_numeric": len(self.numeric),
            "n_categorical": len(self.categorical),
            "n_total": len(self.all_columns),
        }


def infer_layout(
    frame: pd.DataFrame, excluded: tuple[str, ...] = EXCLUDED_COLUMNS
) -> FeatureLayout:
    """Split the gold columns into numeric and categorical feature groups.

    Column order is sorted within each group so that the feature contract is
    deterministic across runs and machines - V0 had no such guarantee.
    """
    usable = [column for column in frame.columns if column not in excluded]
    categorical = sorted(
        column
        for column in usable
        if is_text_dtype(frame[column])
    )
    numeric = sorted(column for column in usable if column not in set(categorical))
    return FeatureLayout(numeric=tuple(numeric), categorical=tuple(categorical))


class ColumnAligner(BaseEstimator, TransformerMixin):
    """Enforce the training-time column contract at inference time.

    Missing columns are a hard error; unexpected extra columns are dropped; the
    order is restored. Silent column reordering is a classic production defect
    and this is the cheapest possible guard against it.
    """

    def __init__(self, columns: tuple[str, ...] | None = None) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> ColumnAligner:
        self.columns_ = tuple(self.columns) if self.columns else tuple(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in self.columns_ if column not in X.columns]
        if missing:
            raise ValueError(f"input is missing required columns: {missing}")
        return X.loc[:, list(self.columns_)]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.columns_, dtype=object)


class NumericGuard(BaseEstimator, TransformerMixin):
    """Force the numeric branch to be genuinely numeric, then neutralise infinities.

    Two distinct failures are handled here, both of them train/serve skew:

    1. **dtype skew.** Training data arrives from Parquet with proper float
       columns. A single-applicant JSON payload arrives as a dict, and any column
       whose value is null becomes ``object`` dtype - which LightGBM rejects
       outright with "pandas dtypes must be int, float or bool". The same
       applicant would score from a file and fail from the API.
    2. **infinities.** The gold contract asserts none today, but a raw applicant
       that bypassed validation could still carry one, and an unguarded ratio
       would propagate it into the estimator.

    A value that genuinely cannot be numeric raises, naming the column, so the
    API can answer 422 instead of scoring nonsense.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> NumericGuard:
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for column in out.columns:
            if is_text_dtype(out[column]):
                try:
                    out[column] = pd.to_numeric(out[column])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"column {column!r} is declared numeric but carries a "
                        f"non-numeric value: {error}"
                    ) from error
        return out.replace([np.inf, -np.inf], np.nan)

    # Required for scikit-learn's pandas output routing to accept this step.
    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


class NormaliseMissing(BaseEstimator, TransformerMixin):
    """Collapse every flavour of "missing" to ``np.nan``.

    ``OrdinalEncoder`` treats a Python ``None`` in an object column as a real
    category but ``np.nan`` as missing. Training data arrives from Parquet as
    NaN, while a JSON API payload arrives as ``None`` - so without this step the
    same semantic state would encode to a different code at training time and at
    inference time (and would in fact land on the *unknown* code, -1). Cheap
    guard against a whole class of train/serve skew.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> NormaliseMissing:
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.where(pd.notna(X), np.nan)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


def build_preprocessor(layout: FeatureLayout, kind: PipelineKind = "tree") -> Pipeline:
    """Assemble the preprocessing pipeline for a model family."""
    if kind == "tree":
        numeric_steps = Pipeline([("clean", NumericGuard())])
        categorical_steps = Pipeline(
            [
                ("normalise", NormaliseMissing()),
                (
                    "encode",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-2,
                    ),
                ),
            ]
        )
    elif kind == "linear":
        numeric_steps = Pipeline(
            [
                ("clean", NumericGuard()),
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]
        )
        categorical_steps = Pipeline(
            [
                ("normalise", NormaliseMissing()),
                ("impute", SimpleImputer(strategy="most_frequent")),
                (
                    "encode",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=0.01,
                        sparse_output=False,
                    ),
                ),
            ]
        )
    else:  # pragma: no cover - guarded by the Literal type
        raise ValueError(f"unknown pipeline kind {kind!r}")

    transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_steps, list(layout.numeric)),
            ("categorical", categorical_steps, list(layout.categorical)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    transformer.set_output(transform="pandas")

    return Pipeline(
        [
            ("align", ColumnAligner(columns=layout.all_columns)),
            ("transform", transformer),
        ]
    )


def build_model_pipeline(
    layout: FeatureLayout, estimator: Any, kind: PipelineKind = "tree"
) -> Pipeline:
    """Preprocessing + estimator as one persistable object.

    This is the artefact the API loads: raw applicant frame in, risk score out.
    """
    preprocessor = build_preprocessor(layout, kind=kind)
    return Pipeline(list(preprocessor.steps) + [("estimator", estimator)])


def fitted_feature_names(pipeline: Pipeline) -> list[str]:
    """Names of the columns the estimator actually receives."""
    transformer = pipeline.named_steps["transform"]
    return [str(name) for name in transformer.get_feature_names_out()]
