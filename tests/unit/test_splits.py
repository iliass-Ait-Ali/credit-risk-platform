"""The canonical split must be exact, stratified, deterministic and disjoint."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_risk.config.settings import ExperimentConfig, SplitConfig
from credit_risk.pipelines.splits import (
    SPLIT_NAMES,
    SplitAssignment,
    assign_splits,
    split_frames,
)


def make_config(seed: int = 42) -> ExperimentConfig:
    return ExperimentConfig(
        random_seed=seed,
        target="TARGET",
        id_column="SK_ID_CURR",
        primary_metric="roc_auc",
        secondary_metrics=("brier",),
        split=SplitConfig(train=0.70, validation=0.15, test=0.15),
    )


@pytest.fixture
def population():
    rng = np.random.default_rng(0)
    ids = np.arange(100_000, 110_000)
    target = (rng.random(10_000) < 0.08).astype(int)
    return ids, target


class TestAssignment:
    def test_every_applicant_gets_exactly_one_split(self, population):
        ids, target = population
        frame = assign_splits(ids, target, make_config())
        assert len(frame) == len(ids)
        assert frame["SK_ID_CURR"].is_unique
        assert set(frame["split"]) == set(SPLIT_NAMES)

    def test_splits_are_disjoint(self, population):
        ids, target = population
        assignment = SplitAssignment(assign_splits(ids, target, make_config()), seed=42)
        parts = [set(assignment.ids(name).tolist()) for name in SPLIT_NAMES]
        assert parts[0] & parts[1] == set()
        assert parts[0] & parts[2] == set()
        assert parts[1] & parts[2] == set()
        assert len(parts[0] | parts[1] | parts[2]) == len(ids)

    def test_proportions_match_the_protocol(self, population):
        ids, target = population
        assignment = SplitAssignment(assign_splits(ids, target, make_config()), seed=42)
        sizes = assignment.sizes()
        assert sizes["train"] / len(ids) == pytest.approx(0.70, abs=0.002)
        assert sizes["validation"] / len(ids) == pytest.approx(0.15, abs=0.002)
        assert sizes["test"] / len(ids) == pytest.approx(0.15, abs=0.002)

    def test_stratification_preserves_the_event_rate(self, population):
        ids, target = population
        frame = assign_splits(ids, target, make_config())
        merged = frame.assign(y=target)
        base = target.mean()
        for name in SPLIT_NAMES:
            rate = merged.loc[merged["split"] == name, "y"].mean()
            assert rate == pytest.approx(base, abs=0.003), name

    def test_same_seed_gives_the_same_assignment(self, population):
        ids, target = population
        first = assign_splits(ids, target, make_config(7))
        second = assign_splits(ids, target, make_config(7))
        pd.testing.assert_frame_equal(first, second)

    def test_different_seed_gives_a_different_assignment(self, population):
        ids, target = population
        first = assign_splits(ids, target, make_config(1))
        second = assign_splits(ids, target, make_config(2))
        assert not first.equals(second)

    def test_duplicate_ids_are_rejected(self):
        ids = np.array([1, 1, 2, 3])
        with pytest.raises(ValueError, match="unique"):
            assign_splits(ids, np.array([0, 1, 0, 1]), make_config())

    def test_length_mismatch_is_rejected(self):
        with pytest.raises(ValueError, match="same length"):
            assign_splits(np.array([1, 2, 3]), np.array([0, 1]), make_config())


class TestSplitFrames:
    def test_target_and_split_columns_are_removed_from_features(self, population):
        ids, target = population
        gold = pd.DataFrame(
            {"SK_ID_CURR": ids, "TARGET": target, "feature": np.arange(len(ids))}
        )
        assignment = SplitAssignment(assign_splits(ids, target, make_config()), seed=42)
        frames = split_frames(gold, assignment)
        for name in SPLIT_NAMES:
            X, y = frames[name]
            assert "TARGET" not in X.columns
            assert "split" not in X.columns
            assert len(X) == len(y)

    def test_row_counts_add_up_to_the_population(self, population):
        ids, target = population
        gold = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": target, "f": 1.0})
        assignment = SplitAssignment(assign_splits(ids, target, make_config()), seed=42)
        frames = split_frames(gold, assignment)
        assert sum(len(frames[name][0]) for name in SPLIT_NAMES) == len(ids)

    def test_unknown_split_name_raises(self, population):
        ids, target = population
        assignment = SplitAssignment(assign_splits(ids, target, make_config()), seed=42)
        with pytest.raises(ValueError, match="unknown split"):
            assignment.ids("holdout")
