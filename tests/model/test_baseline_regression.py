"""Model regression tests against the frozen Legacy V0 baseline.

These read `reports/baseline/baseline_metrics.json` (cheap) and, under the
``slow`` marker, re-score the champion artefact end to end (expensive).
"""

from __future__ import annotations

import numpy as np
import pytest

from credit_risk.config.paths import PATHS

BASELINE_TEST_AUC = 0.7711093656025646
PERFORMANCE_FLOOR = 0.75


class TestBaselineRecord:
    def test_reproduction_status_is_pass(self, baseline_record):
        assert baseline_record["status"] == "PASS"

    def test_every_documented_metric_reproduces(self, baseline_record):
        failures = [
            check
            for check in baseline_record["verification"]["metrics"]
            if check["status"] != "PASS"
        ]
        assert not failures, f"metrics drifted from the V0 documentation: {failures}"

    def test_split_shapes_are_frozen(self, baseline_record):
        sizes = baseline_record["data"]["sizes"]
        assert sizes == {"train": 215257, "validation": 46127, "test": 46127}
        assert baseline_record["data"]["n_features"] == 153

    def test_champion_clears_the_performance_floor(self, baseline_record):
        auc = baseline_record["champion"]["reports"]["test"]["roc_auc"]
        assert auc >= PERFORMANCE_FLOOR
        assert auc == pytest.approx(BASELINE_TEST_AUC, abs=1e-12)

    def test_champion_is_documented_as_miscalibrated(self, baseline_record):
        """The V0 score is not a probability; the record must show that."""
        test = baseline_record["champion"]["reports"]["test"]
        assert test["calibration_bias"] > 0.25
        assert test["mean_predicted_score"] > 4 * test["event_rate"]

    def test_artifact_digests_are_recorded(self, baseline_record):
        digests = baseline_record["data"]["artifact_sha256"]
        assert set(digests) == {"X_train", "y_train", "X_val", "y_val", "X_test", "y_test"}
        assert all(len(value) == 64 for value in digests.values())

    def test_champion_beats_every_v0_challenger_on_auc(self, baseline_record):
        challengers = baseline_record["challengers"]
        if not challengers:
            pytest.skip("baseline was generated with --quick")
        champion_auc = baseline_record["champion"]["reports"]["test"]["roc_auc"]
        best_challenger = max(entry["test"]["roc_auc"] for entry in challengers.values())
        assert champion_auc >= best_challenger

    def test_top_decile_concentrates_risk(self, baseline_record):
        deciles = baseline_record["champion"]["test_deciles"]
        assert deciles[0]["lift"] > 2.0
        assert deciles[0]["event_rate"] > deciles[-1]["event_rate"]


@pytest.mark.slow
class TestChampionArtifact:
    """End-to-end re-scoring; needs data/processed + models on disk."""

    @pytest.fixture(scope="class")
    def scored(self):
        pytest.importorskip("lightgbm")
        if not (PATHS.legacy_models / "best_model.joblib").exists():
            pytest.skip("legacy champion artefact not available")
        from credit_risk.data.legacy import load_legacy_model, load_legacy_splits

        splits = load_legacy_splits(with_digests=False)
        model, provenance = load_legacy_model()
        scores = model.predict_proba(splits.X_test)[:, 1]
        return splits, provenance, scores

    def test_feature_contract_matches_the_split(self, scored):
        splits, provenance, _ = scored
        assert provenance["n_features_in"] == splits.X_train.shape[1]

    def test_scores_are_valid_probabilities_in_range(self, scored):
        _, _, scores = scored
        assert scores.min() >= 0.0 and scores.max() <= 1.0
        assert not np.isnan(scores).any()

    def test_test_auc_is_bit_stable(self, scored):
        from sklearn.metrics import roc_auc_score

        splits, _, scores = scored
        assert roc_auc_score(splits.y_test, scores) == pytest.approx(
            BASELINE_TEST_AUC, abs=1e-15
        )

    def test_no_target_column_leaked_into_features(self, scored):
        splits, _, _ = scored
        forbidden = {"TARGET", "SK_ID_CURR"}
        assert not forbidden & set(splits.X_train.columns)
