"""The pipeline must be leakage-safe, order-safe and round-trip through joblib.

The leakage tests are the point of Phase 4: they assert that a statistic fitted
on training data does not change when the pipeline later sees other data — which
is precisely what V0's notebook preprocessing could not guarantee.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from credit_risk.pipelines.preprocessing import (
    ColumnAligner,
    FeatureLayout,
    NumericGuard,
    build_model_pipeline,
    build_preprocessor,
    infer_layout,
)


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4, 5, 6],
            "TARGET": [0, 1, 0, 1, 0, 1],
            "amount": [10.0, 20.0, np.nan, 40.0, 50.0, 60.0],
            "ratio": [0.1, 0.2, 0.3, np.inf, 0.5, 0.6],
            "grade": ["A", "B", "A", "B", "A", None],
        }
    )


@pytest.fixture
def layout(frame) -> FeatureLayout:
    return infer_layout(frame)


class TestLayout:
    def test_identifier_and_target_are_never_features(self, layout):
        assert "SK_ID_CURR" not in layout.all_columns
        assert "TARGET" not in layout.all_columns

    def test_columns_are_split_by_dtype(self, layout):
        assert layout.categorical == ("grade",)
        assert layout.numeric == ("amount", "ratio")

    def test_order_is_deterministic(self, frame):
        shuffled = frame[["grade", "TARGET", "ratio", "SK_ID_CURR", "amount"]]
        assert infer_layout(shuffled).all_columns == infer_layout(frame).all_columns


class TestColumnAligner:
    def test_restores_training_column_order(self, frame, layout):
        aligner = ColumnAligner(columns=layout.all_columns).fit(frame)
        shuffled = frame[["grade", "ratio", "amount"]]
        assert list(aligner.transform(shuffled).columns) == list(layout.all_columns)

    def test_missing_column_is_a_hard_error(self, frame, layout):
        aligner = ColumnAligner(columns=layout.all_columns).fit(frame)
        with pytest.raises(ValueError, match="missing required columns"):
            aligner.transform(frame.drop(columns=["amount"]))

    def test_unexpected_extra_column_is_dropped(self, frame, layout):
        aligner = ColumnAligner(columns=layout.all_columns).fit(frame)
        extra = frame.assign(surprise=1.0)
        assert "surprise" not in aligner.transform(extra).columns


class TestNumericGuard:
    def test_infinities_become_nan(self):
        transformer = NumericGuard().fit(pd.DataFrame({"x": [1.0]}))
        out = transformer.transform(pd.DataFrame({"x": [np.inf, -np.inf, 1.0]}))
        assert out["x"].isna().sum() == 2
        assert out["x"].iloc[2] == 1.0

    def test_all_null_object_column_becomes_float(self):
        """A one-row JSON payload gives object dtype where Parquet gives float."""
        transformer = NumericGuard().fit(pd.DataFrame({"x": [1.0, 2.0]}))
        out = transformer.transform(pd.DataFrame({"x": [None]}, dtype=object))
        assert out["x"].dtype.kind == "f"
        assert out["x"].isna().all()

    def test_numeric_strings_are_coerced(self):
        transformer = NumericGuard().fit(pd.DataFrame({"x": [1.0]}))
        out = transformer.transform(pd.DataFrame({"x": ["3.5"]}, dtype=object))
        assert out["x"].iloc[0] == pytest.approx(3.5)

    def test_genuinely_non_numeric_value_raises_naming_the_column(self):
        transformer = NumericGuard().fit(pd.DataFrame({"x": [1.0]}))
        with pytest.raises(ValueError, match="'x' is declared numeric"):
            transformer.transform(pd.DataFrame({"x": ["not a number"]}, dtype=object))


class TestTreePipeline:
    def test_keeps_nans_for_native_handling(self, frame, layout):
        pipeline = build_preprocessor(layout, kind="tree").fit(frame)
        out = pipeline.transform(frame)
        assert out["amount"].isna().sum() == 1

    def test_infinity_is_neutralised(self, frame, layout):
        pipeline = build_preprocessor(layout, kind="tree").fit(frame)
        out = pipeline.transform(frame)
        assert not np.isinf(out["ratio"].to_numpy()).any()

    def test_unseen_category_maps_to_the_unknown_code(self, frame, layout):
        pipeline = build_preprocessor(layout, kind="tree").fit(frame)
        unseen = frame.assign(grade=["A", "B", "A", "B", "A", "ZZZ"])
        out = pipeline.transform(unseen)
        assert out["grade"].iloc[5] == -1

    def test_missing_category_maps_to_the_declared_missing_code(self, frame, layout):
        pipeline = build_preprocessor(layout, kind="tree").fit(frame)
        out = pipeline.transform(frame)
        assert out["grade"].iloc[5] == -2

    def test_none_and_nan_encode_identically(self, frame, layout):
        """Train/serve skew guard: Parquet gives NaN, a JSON payload gives None."""
        pipeline = build_preprocessor(layout, kind="tree").fit(frame)
        with_none = frame.assign(grade=["A", "B", "A", "B", "A", None])
        with_nan = frame.assign(grade=["A", "B", "A", "B", "A", np.nan])
        np.testing.assert_array_equal(
            pipeline.transform(with_none)["grade"].to_numpy(),
            pipeline.transform(with_nan)["grade"].to_numpy(),
        )
        assert pipeline.transform(with_none)["grade"].iloc[5] == -2


class TestLinearPipeline:
    def test_imputes_scales_and_encodes(self, frame, layout):
        pipeline = build_preprocessor(layout, kind="linear").fit(frame)
        out = pipeline.transform(frame)
        assert not out.isna().any().any()
        assert out.shape[1] > len(layout.all_columns)

    def test_missing_indicator_is_added(self, frame, layout):
        pipeline = build_preprocessor(layout, kind="linear").fit(frame)
        out = pipeline.transform(frame)
        assert any("missing" in str(column) for column in out.columns)


class TestLeakageSafety:
    """A statistic fitted on train must not move when other data arrives."""

    def test_imputation_uses_only_the_fitting_data(self, frame, layout):
        train = frame.iloc[:3]
        pipeline = build_preprocessor(layout, kind="linear").fit(train)
        imputer = pipeline.named_steps["transform"].named_transformers_["numeric"]
        fitted_median = imputer.named_steps["impute"].statistics_[0]
        # median of [10, 20] (row 3 is NaN) = 15
        assert fitted_median == pytest.approx(15.0)

        # Transforming a very different frame must not change the statistic.
        pipeline.transform(frame.iloc[3:])
        assert imputer.named_steps["impute"].statistics_[0] == pytest.approx(15.0)

    def test_scaler_statistics_are_frozen_after_fit(self, frame, layout):
        train = frame.iloc[:3]
        pipeline = build_preprocessor(layout, kind="linear").fit(train)
        scaler = (
            pipeline.named_steps["transform"]
            .named_transformers_["numeric"]
            .named_steps["scale"]
        )
        before = scaler.mean_.copy()
        pipeline.transform(frame)
        np.testing.assert_allclose(scaler.mean_, before)

    def test_categories_are_frozen_after_fit(self, frame, layout):
        pipeline = build_preprocessor(layout, kind="tree").fit(frame.iloc[:2])
        encoder = (
            pipeline.named_steps["transform"]
            .named_transformers_["categorical"]
            .named_steps["encode"]
        )
        before = [set(c) for c in encoder.categories_]
        pipeline.transform(frame)
        assert [set(c) for c in encoder.categories_] == before


class TestModelPipeline:
    @pytest.fixture
    def fitted(self, frame, layout):
        pipeline = build_model_pipeline(
            layout, LogisticRegression(max_iter=200), kind="linear"
        )
        return pipeline.fit(frame, frame["TARGET"])

    def test_scores_raw_frames_end_to_end(self, fitted, frame):
        scores = fitted.predict_proba(frame)[:, 1]
        assert scores.shape == (len(frame),)
        assert ((scores >= 0) & (scores <= 1)).all()

    def test_column_order_does_not_change_the_score(self, fitted, frame):
        shuffled = frame[["grade", "TARGET", "ratio", "SK_ID_CURR", "amount"]]
        np.testing.assert_allclose(
            fitted.predict_proba(frame)[:, 1], fitted.predict_proba(shuffled)[:, 1]
        )

    def test_serialisation_round_trip_is_exact(self, fitted, frame, tmp_path):
        import joblib

        path = tmp_path / "pipeline.joblib"
        joblib.dump(fitted, path)
        reloaded = joblib.load(path)
        np.testing.assert_allclose(
            fitted.predict_proba(frame)[:, 1], reloaded.predict_proba(frame)[:, 1]
        )

    def test_identifier_cannot_influence_the_score(self, fitted, frame):
        """SK_ID_CURR is excluded by the layout, so changing it must be inert."""
        altered = frame.assign(SK_ID_CURR=frame["SK_ID_CURR"] * 7 + 13)
        np.testing.assert_allclose(
            fitted.predict_proba(frame)[:, 1], fitted.predict_proba(altered)[:, 1]
        )

    def test_target_cannot_influence_the_score(self, fitted, frame):
        flipped = frame.assign(TARGET=1 - frame["TARGET"])
        np.testing.assert_allclose(
            fitted.predict_proba(frame)[:, 1], fitted.predict_proba(flipped)[:, 1]
        )
