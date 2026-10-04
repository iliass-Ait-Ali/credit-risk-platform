"""Silver-zone integration tests: the built aggregates and the leakage matrix."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from credit_risk.config.paths import PATHS
from credit_risk.features.specs import SILVER_BLOCKS, all_features

POPULATION = 307_511


@pytest.fixture(scope="module")
def manifest() -> dict:
    path = PATHS.reports / "data" / "silver_manifest.json"
    if not path.exists():
        pytest.skip("run `python scripts/build_silver.py` first")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def matrix() -> pd.DataFrame:
    path = PATHS.reports / "feature_availability_matrix.csv"
    if not path.exists():
        pytest.skip("run `python scripts/build_silver.py` first")
    return pd.read_csv(path)


class TestManifest:
    def test_status_is_pass(self, manifest):
        assert manifest["status"] == "PASS"

    def test_every_declared_block_was_built(self, manifest):
        assert set(manifest["blocks"]) == {block.name for block in SILVER_BLOCKS}

    def test_built_feature_count_matches_the_declarations(self, manifest):
        declared_kept = sum(len(block.kept) for block in SILVER_BLOCKS)
        assert manifest["totals"]["features_kept"] == declared_kept
        assert manifest["feature_summary"]["kept"] == declared_kept

    def test_the_dropped_feature_was_not_built(self, manifest):
        dropped = {f.name for f in all_features() if f.decision == "DROP"}
        assert dropped
        built = {
            name for entry in manifest["blocks"].values() for name in entry["null_shares"]
        }
        assert built & dropped == set()

    def test_population_is_the_training_table(self, manifest):
        assert manifest["applicant_population"] == POPULATION

    def test_coverage_is_a_share_not_a_row_count(self, manifest):
        """Regression: coverage once exceeded 100% by counting test-set applicants."""
        for name, entry in manifest["blocks"].items():
            assert 0.0 < entry["coverage"] <= 1.0, name
            assert entry["applicants_in_population"] <= POPULATION, name
            assert entry["applicants_in_population"] <= entry["applicants"], name

    def test_history_blocks_cover_a_plausible_share_of_applicants(self, manifest):
        blocks = manifest["blocks"]
        # Most applicants have prior Home Credit activity ...
        assert blocks["previous_application"]["coverage"] > 0.90
        assert blocks["installments_payments"]["coverage"] > 0.90
        # ... but revolving products and bureau month-histories are much rarer.
        assert blocks["credit_card_balance"]["coverage"] < 0.50
        assert blocks["bureau_balance"]["coverage"] < 0.50

    def test_build_stayed_out_of_core(self, manifest):
        assert manifest["peak_rss_during_build_mb"] < 1024

    def test_generated_sql_is_recorded_for_every_block(self, manifest):
        for name, entry in manifest["blocks"].items():
            assert entry["sql"].startswith("SELECT SK_ID_CURR"), name
            assert "GROUP BY SK_ID_CURR" in entry["sql"], name


class TestAvailabilityMatrix:
    def test_every_history_feature_has_a_row(self, matrix):
        """The matrix also carries the application-level features (see test_gold)."""
        declared = {feature.name for feature in all_features()}
        assert declared <= set(matrix["feature_name"])
        assert matrix["feature_name"].is_unique

    def test_required_columns_are_present(self, matrix):
        assert set(matrix.columns) == {
            "feature_name",
            "source_table",
            "definition",
            "aggregation",
            "availability_time",
            "potential_leakage",
            "decision",
            "reason",
        }

    def test_no_cell_is_empty(self, matrix):
        assert not matrix.isna().any().any()
        assert (matrix.map(lambda value: len(str(value).strip()) > 0)).all().all()

    def test_leakage_rows_are_dropped(self, matrix):
        leaking = matrix[matrix["potential_leakage"] == "LEAKAGE"]
        assert len(leaking) >= 1
        assert (leaking["decision"] == "DROP").all()

    def test_the_analysis_actually_rejected_something(self, matrix):
        """An availability matrix where nothing is ever rejected proves nothing."""
        assert (matrix["decision"] == "DROP").sum() >= 1


@pytest.mark.slow
class TestSilverFiles:
    @pytest.fixture(scope="class")
    def con(self):
        duckdb = pytest.importorskip("duckdb")
        from credit_risk.features.silver import silver_path

        if not silver_path("bureau").exists():
            pytest.skip("silver zone not built")
        connection = duckdb.connect()
        yield connection
        connection.close()

    def test_every_block_is_keyed_uniquely_by_applicant(self, con):
        from credit_risk.data.bronze import quote_path
        from credit_risk.features.silver import silver_path

        for block in SILVER_BLOCKS:
            relation = f"read_parquet('{quote_path(silver_path(block.name))}')"
            rows, distinct = con.execute(
                f"SELECT count(*), count(DISTINCT SK_ID_CURR) FROM {relation}"
            ).fetchone()
            assert rows == distinct, block.name

    def test_no_target_column_leaked_into_the_features(self, con):
        from credit_risk.data.bronze import quote_path
        from credit_risk.features.silver import silver_path

        for block in SILVER_BLOCKS:
            relation = f"read_parquet('{quote_path(silver_path(block.name))}')"
            columns = [
                row[0]
                for row in con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()
            ]
            assert "TARGET" not in columns, block.name

    def test_ratios_stay_inside_their_natural_range(self, con):
        from credit_risk.data.bronze import quote_path
        from credit_risk.features.silver import silver_path

        relation = f"read_parquet('{quote_path(silver_path('bureau'))}')"
        low, high = con.execute(
            f"SELECT min(BUREAU_ACTIVE_RATIO), max(BUREAU_ACTIVE_RATIO) FROM {relation}"
        ).fetchone()
        assert 0.0 <= low <= high <= 1.0

    def test_no_infinite_values_survive_the_nullif_guards(self, con):
        from credit_risk.data.bronze import quote_path
        from credit_risk.features.silver import silver_path

        relation = f"read_parquet('{quote_path(silver_path('credit_card_balance'))}')"
        (infinite,) = con.execute(
            f"SELECT count(*) FROM {relation} WHERE isinf(CC_UTILISATION_MEAN)"
        ).fetchone()
        assert infinite == 0
