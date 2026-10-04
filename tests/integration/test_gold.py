"""Gold-zone integration tests: the model-ready table and its scoring twin."""

from __future__ import annotations

import json

import pytest

from credit_risk.config.paths import PATHS
from credit_risk.features.application import APPLICATION_FEATURES, DAYS_EMPLOYED_SENTINEL
from credit_risk.features.gold import history_indicator
from credit_risk.features.specs import SILVER_BLOCKS, all_features

POPULATION = 307_511
SCORING_ROWS = 48_744


@pytest.fixture(scope="module")
def manifest() -> dict:
    path = PATHS.reports / "data" / "gold_manifest.json"
    if not path.exists():
        pytest.skip("run `python scripts/build_gold.py` first")
    return json.loads(path.read_text(encoding="utf-8"))


class TestManifest:
    def test_status_and_checks(self, manifest):
        assert manifest["status"] == "PASS"
        assert all(check["status"] == "PASS" for check in manifest["checks"])

    def test_one_row_per_applicant(self, manifest):
        assert manifest["modelling"]["rows"] == POPULATION
        assert manifest["scoring"]["rows"] == SCORING_ROWS

    def test_event_rate_survives_the_joins(self, manifest):
        """A fan-out bug in any LEFT JOIN would move this number."""
        assert manifest["modelling"]["event_rate"] == pytest.approx(0.080729, abs=1e-6)

    def test_column_budget_adds_up(self, manifest):
        m = manifest["modelling"]
        assert m["derived_columns"] == len(
            [f for f in APPLICATION_FEATURES if f.decision == "KEEP"]
        )
        assert m["history_columns"] == sum(len(block.kept) for block in SILVER_BLOCKS)
        assert m["indicator_columns"] == len(SILVER_BLOCKS)
        total = (
            m["application_columns"]
            + m["derived_columns"]
            + m["history_columns"]
            + m["indicator_columns"]
        )
        assert total == m["columns"]

    def test_scoring_table_differs_only_by_the_target(self, manifest):
        assert manifest["scoring"]["columns"] == manifest["modelling"]["columns"] - 1

    def test_history_indicators_match_the_silver_coverage(self, manifest):
        coverage = manifest["modelling"]["history_coverage"]
        assert set(coverage) == {history_indicator(b.name) for b in SILVER_BLOCKS}
        assert coverage["HAS_BUREAU_HISTORY"] == pytest.approx(0.857, abs=0.01)
        assert coverage["HAS_CREDIT_CARD_BALANCE_HISTORY"] == pytest.approx(0.283, abs=0.01)

    def test_matrix_now_covers_application_features_too(self, manifest):
        summary = manifest["availability_summary"]
        assert summary["application_features"] == len(APPLICATION_FEATURES)
        assert summary["declared"] == len(all_features()) + len(APPLICATION_FEATURES)
        assert summary["kept"] + summary["dropped"] == summary["declared"]
        assert summary["dropped"] >= 1

    def test_nothing_is_imputed_in_gold(self, manifest):
        """Imputation is a fitted statistic; gold must still carry its NULLs."""
        nulls = manifest["modelling"]["null_shares"]
        assert nulls["EXT_SOURCE_1"] > 0.5
        assert nulls["BUREAU_COUNT"] > 0.1


@pytest.mark.slow
class TestGoldFile:
    @pytest.fixture(scope="class")
    def con(self):
        duckdb = pytest.importorskip("duckdb")
        from credit_risk.features.gold import gold_path

        if not gold_path().exists():
            pytest.skip("gold zone not built")
        connection = duckdb.connect()
        yield connection
        connection.close()

    @pytest.fixture(scope="class")
    def relation(self):
        from credit_risk.data.bronze import quote_path
        from credit_risk.features.gold import gold_path

        return f"read_parquet('{quote_path(gold_path())}')"

    def test_applicant_key_is_unique(self, con, relation):
        rows, distinct = con.execute(
            f"SELECT count(*), count(DISTINCT SK_ID_CURR) FROM {relation}"
        ).fetchone()
        assert rows == distinct == POPULATION

    def test_target_is_binary(self, con, relation):
        values, minimum, maximum = con.execute(
            f"SELECT count(DISTINCT TARGET), min(TARGET), max(TARGET) FROM {relation}"
        ).fetchone()
        assert (values, minimum, maximum) == (2, 0, 1)

    def test_days_employed_sentinel_is_flagged_and_neutralised(self, con, relation):
        flagged, employed_present = con.execute(
            f"SELECT avg(FLAG_DAYS_EMPLOYED_ANOMALY), "
            f"count(*) FILTER (WHERE FLAG_DAYS_EMPLOYED_ANOMALY = 1 "
            f"AND EMPLOYED_YEARS IS NOT NULL) FROM {relation}"
        ).fetchone()
        assert flagged == pytest.approx(0.1801, abs=1e-3)
        assert employed_present == 0, "the sentinel must not survive as a duration"

    def test_no_derived_feature_is_infinite(self, con, relation):
        ratios = [
            "CREDIT_INCOME_RATIO",
            "ANNUITY_INCOME_RATIO",
            "CREDIT_TERM",
            "CREDIT_GOODS_RATIO",
            "INCOME_PER_PERSON",
            "CHILDREN_RATIO",
        ]
        expression = " + ".join(f"count(*) FILTER (WHERE isinf({r}))" for r in ratios)
        (infinite,) = con.execute(f"SELECT {expression} FROM {relation}").fetchone()
        assert infinite == 0

    def test_ext_source_reduction_ignores_missing_scores(self, con, relation):
        """EXT_SOURCE_1 is absent on 56% of rows; the mean must not treat that as 0."""
        wrong = con.execute(
            f"SELECT count(*) FROM {relation} "
            f"WHERE EXT_SOURCE_COUNT = 1 AND EXT_SOURCE_MEAN <> EXT_SOURCE_MIN"
        ).fetchone()[0]
        assert wrong == 0
        none_present = con.execute(
            f"SELECT count(*) FROM {relation} "
            f"WHERE EXT_SOURCE_COUNT = 0 AND EXT_SOURCE_MEAN IS NOT NULL"
        ).fetchone()[0]
        assert none_present == 0

    def test_history_indicator_agrees_with_the_values(self, con, relation):
        """Indicator 0 must mean every value from that block is NULL."""
        contradictions = con.execute(
            f"SELECT count(*) FROM {relation} "
            f"WHERE HAS_BUREAU_HISTORY = 0 AND BUREAU_COUNT IS NOT NULL"
        ).fetchone()[0]
        assert contradictions == 0

    def test_no_history_row_was_fabricated(self, con, relation):
        present = con.execute(
            f"SELECT count(*) FROM {relation} "
            f"WHERE HAS_BUREAU_HISTORY = 1 AND BUREAU_COUNT IS NULL"
        ).fetchone()[0]
        assert present == 0

    def test_sentinel_constant_matches_the_data(self, con):
        from credit_risk.data.bronze import bronze_relation

        (rows,) = con.execute(
            f"SELECT count(*) FROM {bronze_relation('application_train')} "
            f"WHERE DAYS_EMPLOYED = {DAYS_EMPLOYED_SENTINEL}"
        ).fetchone()
        assert rows == 55_374
