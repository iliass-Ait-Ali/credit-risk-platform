"""WoE, IV and point scaling, checked against hand-computed values.

A scorecard's whole value is that a human can reproduce it with a calculator, so
these tests do exactly that rather than comparing the code against itself.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from credit_risk.scorecard.model import fit_scorecard
from credit_risk.scorecard.woe import (
    LAPLACE,
    MISSING_LABEL,
    ScoreScaling,
    bin_categorical,
    bin_numeric,
)


class TestScoreScaling:
    def test_pdo_doubles_the_odds_by_construction(self):
        scaling = ScoreScaling(base_score=600, base_odds=50, pdo=20)
        odds = 50.0
        points_1 = scaling.to_points(math.log(odds))
        points_2 = scaling.to_points(math.log(odds * 2))
        assert float(points_2 - points_1) == pytest.approx(20.0)

    def test_base_odds_maps_to_base_score(self):
        scaling = ScoreScaling(base_score=600, base_odds=50, pdo=20)
        assert float(scaling.to_points(math.log(50))) == pytest.approx(600.0)

    def test_factor_and_offset_match_the_documented_formula(self):
        scaling = ScoreScaling(base_score=660, base_odds=72, pdo=40)
        assert scaling.factor == pytest.approx(40 / math.log(2))
        assert scaling.offset == pytest.approx(660 - scaling.factor * math.log(72))

    def test_lower_risk_scores_higher(self):
        scaling = ScoreScaling()
        assert scaling.to_points(math.log(100)) > scaling.to_points(math.log(10))


class TestCategoricalWoE:
    @pytest.fixture
    def binning(self):
        # A: 80 rows, 8 events (10%); B: 20 rows, 8 events (40%)
        values = pd.Series(["A"] * 80 + ["B"] * 20)
        y = np.array([1] * 8 + [0] * 72 + [1] * 8 + [0] * 12)
        return bin_categorical(values, y, "grade", min_share=0.05)

    def test_one_bin_per_category(self, binning):
        assert {b.label for b in binning.bins} == {"A", "B"}

    def test_event_rates_are_correct(self, binning):
        rates = {b.label: b.event_rate for b in binning.bins}
        assert rates["A"] == pytest.approx(0.10)
        assert rates["B"] == pytest.approx(0.40)

    def test_woe_matches_the_hand_computed_value(self, binning):
        """WoE = ln((good_i/Good) / (bad_i/Bad)) with Laplace smoothing."""
        good_total, bad_total, n_bins = 84.0, 16.0, 2
        for label, good, bad in (("A", 72.0, 8.0), ("B", 12.0, 8.0)):
            expected = math.log(
                ((good + LAPLACE) / (good_total + LAPLACE * n_bins))
                / ((bad + LAPLACE) / (bad_total + LAPLACE * n_bins))
            )
            actual = next(b.woe for b in binning.bins if b.label == label)
            assert actual == pytest.approx(expected), label

    def test_low_risk_bin_has_positive_woe(self, binning):
        """Stated sign convention: positive WoE = proportionally more goods."""
        woe = {b.label: b.woe for b in binning.bins}
        assert woe["A"] > 0 > woe["B"]

    def test_iv_is_the_sum_of_contributions(self, binning):
        assert binning.iv == pytest.approx(sum(b.iv_contribution for b in binning.bins))

    def test_iv_strength_band_is_reported(self, binning):
        assert binning.strength in {
            "unpredictive",
            "weak",
            "medium",
            "strong",
            "suspiciously strong",
        }

    def test_rare_levels_are_pooled(self):
        values = pd.Series(["A"] * 95 + ["Z"] * 2 + ["Y"] * 3)
        y = np.concatenate([np.zeros(95, int), np.ones(5, int)])
        binning = bin_categorical(values, y, "grade", min_share=0.05)
        assert "OTHER" in {b.label for b in binning.bins}

    def test_missing_gets_its_own_bin(self):
        values = pd.Series(["A"] * 50 + ["B"] * 30 + [None] * 20)
        y = np.array([0] * 50 + [1] * 30 + [1] * 20)
        binning = bin_categorical(values, y, "grade", min_share=0.05)
        assert MISSING_LABEL in {b.label for b in binning.bins}

    def test_transform_maps_values_to_their_woe(self, binning):
        out = binning.transform(pd.Series(["A", "B"]))
        woe = {b.label: b.woe for b in binning.bins}
        assert out[0] == pytest.approx(woe["A"])
        assert out[1] == pytest.approx(woe["B"])

    def test_unseen_category_is_neutral_not_a_guess(self, binning):
        assert binning.transform(pd.Series(["NEVER_SEEN"]))[0] == 0.0

    def test_single_class_input_is_rejected(self):
        with pytest.raises(ValueError, match="both classes"):
            bin_categorical(pd.Series(["A", "B"]), np.array([0, 0]), "grade")


class TestNumericWoE:
    @pytest.fixture
    def binning(self):
        rng = np.random.default_rng(2)
        values = pd.Series(rng.uniform(0, 1, 5000))
        y = (rng.random(5000) < values * 0.3).astype(int)
        return bin_numeric(values, y, "score", n_bins=5)

    def test_bins_are_contiguous_and_cover_the_range(self, binning):
        """No gaps: a value in a dropped bin would silently score a neutral WoE."""
        numeric = [b for b in binning.bins if b.label != MISSING_LABEL]
        assert numeric[0].lower == -np.inf
        assert numeric[-1].upper == np.inf
        for left, right in itertools.pairwise(numeric):
            assert left.upper == right.lower

    def test_undersized_bins_are_merged_not_dropped(self):
        values = pd.Series(list(np.linspace(0, 1, 990)) + [50.0] * 10)
        rng = np.random.default_rng(0)
        y = (rng.random(1000) < 0.2).astype(int)
        binning = bin_numeric(values, y, "skewed", n_bins=10, min_share=0.05)
        numeric = [b for b in binning.bins if b.label != MISSING_LABEL]
        for left, right in itertools.pairwise(numeric):
            assert left.upper == right.lower
        assert sum(b.count for b in binning.bins) == 1000

    def test_every_row_lands_in_exactly_one_bin(self, binning):
        assert sum(b.count for b in binning.bins) == 5000

    def test_woe_decreases_as_risk_increases(self, binning):
        numeric = [b for b in binning.bins if b.label != MISSING_LABEL]
        assert numeric[0].woe > numeric[-1].woe

    def test_missing_values_get_their_own_bin(self):
        values = pd.Series([1.0, 2.0, 3.0, 4.0] * 25 + [np.nan] * 20)
        y = np.array([0, 0, 1, 1] * 25 + [1] * 20)
        binning = bin_numeric(values, y, "amount", n_bins=4, min_share=0.01)
        labels = {b.label for b in binning.bins}
        assert MISSING_LABEL in labels
        missing = next(b for b in binning.bins if b.label == MISSING_LABEL)
        assert missing.count == 20

    def test_transform_is_finite_everywhere(self, binning):
        out = binning.transform(pd.Series([-99.0, 0.5, 99.0, np.nan]))
        assert np.isfinite(out).all()


class TestFittedScorecard:
    @pytest.fixture(scope="class")
    def data(self):
        rng = np.random.default_rng(9)
        n = 6000
        ext = rng.uniform(0, 1, n)
        income = rng.lognormal(11, 0.5, n)
        grade = rng.choice(["A", "B", "C"], n, p=[0.5, 0.3, 0.2])
        logit = -2.5 - 2.0 * ext + 0.6 * (grade == "C")
        y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
        X = pd.DataFrame({"ext": ext, "income": income, "grade": grade})
        return X, y

    @pytest.fixture(scope="class")
    def card(self, data):
        X, y = data
        return fit_scorecard(X, y, min_iv=0.01, max_features=5)

    def test_it_selects_the_informative_features(self, card):
        assert "ext" in card.selected

    def test_iv_table_is_ranked(self, card):
        iv = card.iv_table["iv"].to_numpy()
        assert (np.diff(iv) <= 1e-12).all()

    def test_probabilities_are_in_range(self, card, data):
        X, _ = data
        risk = card.predict_risk(X)
        assert risk.min() >= 0 and risk.max() <= 1

    def test_it_discriminates(self, card, data):
        from sklearn.metrics import roc_auc_score

        X, y = data
        assert roc_auc_score(y, card.predict_risk(X)) > 0.6

    def test_points_move_opposite_to_risk(self, card, data):
        """Points are linear in log-odds and risk is a sigmoid of them, so the
        relationship is strictly monotonic but not linear: rank correlation is
        exactly -1 while Pearson correlation is not."""
        from scipy.stats import spearmanr

        X, _ = data
        risk = card.predict_risk(X)
        points = card.score(X)
        assert spearmanr(risk, points).statistic == pytest.approx(-1.0, abs=1e-9)

    def test_points_are_reproducible_from_the_published_pieces(self, card, data):
        """A reviewer with the WoE table and coefficients gets the same score."""
        X, _ = data
        row = X.iloc[0]
        manual = card.intercept + sum(
            float(card.binnings[name].transform(pd.Series([row[name]]))[0])
            * card.coefficients[name]
            for name in card.selected
        )
        expected = card.scaling.to_points(-manual)
        assert float(card.score(X.iloc[[0]])[0]) == pytest.approx(float(expected))

    def test_explanation_covers_every_selected_feature(self, card, data):
        X, _ = data
        explanation = card.explain(X.iloc[0])
        assert {entry["feature"] for entry in explanation} == set(card.selected)
        assert all("points" in entry and "bin" in entry for entry in explanation)

    def test_explanation_is_ordered_worst_first(self, card, data):
        X, _ = data
        points = [entry["points"] for entry in card.explain(X.iloc[0])]
        assert points == sorted(points)

    def test_serialisable_summary(self, card):
        payload = card.to_dict()
        assert set(payload) == {
            "selected_features",
            "intercept",
            "coefficients",
            "scaling",
            "iv_table",
        }
        assert payload["scaling"]["pdo"] == 20.0
