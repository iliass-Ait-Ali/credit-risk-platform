"""Bronze-zone integration tests.

Fast assertions run against the committed manifest; anything that reads the
Parquet files is marked ``slow``. Both skip cleanly when the bronze zone has not
been built yet.
"""

from __future__ import annotations

import json

import pytest

from credit_risk.config.paths import PATHS
from credit_risk.data.raw_tables import HISTORY_TABLES, RAW_TABLES

EXPECTED_ROWS = {
    "application_train": 307_511,
    "application_test": 48_744,
    "bureau": 1_716_428,
    "bureau_balance": 27_299_925,
    "previous_application": 1_670_214,
    "POS_CASH_balance": 10_001_358,
    "credit_card_balance": 3_840_312,
    "installments_payments": 13_605_401,
}


@pytest.fixture(scope="module")
def manifest() -> dict:
    path = PATHS.reports / "data" / "bronze_manifest.json"
    if not path.exists():
        pytest.skip("run `python scripts/build_bronze.py` first")
    return json.loads(path.read_text(encoding="utf-8"))


class TestManifest:
    def test_build_status_is_pass(self, manifest):
        assert manifest["status"] == "PASS"
        assert manifest["key_failures"] == []

    def test_every_declared_table_was_built(self, manifest):
        assert set(manifest["tables"]) == set(RAW_TABLES)

    @pytest.mark.parametrize("table", sorted(EXPECTED_ROWS))
    def test_row_counts_are_frozen(self, manifest, table):
        assert manifest["tables"][table]["rows"] == EXPECTED_ROWS[table]

    def test_declared_grain_holds_where_declared(self, manifest):
        for name, entry in manifest["tables"].items():
            for check in entry["key_checks"]:
                assert check["status"] in {"PASS", "NOT_DECLARED"}, (
                    f"{name}: {check['check']} = {check['status']}"
                )

    def test_parquet_is_materially_smaller_than_csv(self, manifest):
        totals = manifest["totals"]
        assert totals["parquet_bytes"] < totals["csv_bytes"] / 3

    def test_build_stayed_out_of_core(self, manifest):
        """2.5 GB of input must not become 2.5 GB of resident memory."""
        totals = manifest["totals"]
        assert manifest["peak_rss_during_build_mb"] < totals["csv_bytes"] / 1024**2 / 2

    def test_target_only_exists_in_application_train(self, manifest):
        for name, entry in manifest["tables"].items():
            has_target = "TARGET" in entry["dtypes"]
            assert has_target == RAW_TABLES[name].has_target, name

    def test_days_employed_sentinel_is_quantified(self, manifest):
        sentinel = manifest["tables"]["application_train"]["sentinels"]["DAYS_EMPLOYED"]
        assert sentinel["sentinel_value"] == 365243
        assert 0.17 < sentinel["share"] < 0.19

    def test_every_history_table_has_an_integrity_check(self, manifest):
        checked = {check["child"] for check in manifest["referential_integrity"]}
        assert checked == set(HISTORY_TABLES)

    def test_orphan_shares_are_plausible(self, manifest):
        """History rows may belong to test applicants, but not to nobody."""
        for check in manifest["referential_integrity"]:
            assert 0.70 <= check["match_share"] <= 1.0, check
            assert 0.80 <= check["key_match_share"] <= 1.0, check


@pytest.mark.slow
class TestBronzeFiles:
    @pytest.fixture(scope="class")
    def con(self):
        duckdb = pytest.importorskip("duckdb")
        if not (PATHS.bronze / "application_train.parquet").exists():
            pytest.skip("bronze zone not built")
        connection = duckdb.connect()
        yield connection
        connection.close()

    def test_bronze_matches_raw_row_counts(self, con):
        """Bronze must be a faithful copy: no rows gained, none lost."""
        from credit_risk.data.bronze import bronze_relation, read_csv_expr

        for table in ("application_train", "bureau"):
            (raw_rows,) = con.execute(f"SELECT count(*) FROM {read_csv_expr(table)}").fetchone()
            (bronze_rows,) = con.execute(
                f"SELECT count(*) FROM {bronze_relation(table)}"
            ).fetchone()
            assert raw_rows == bronze_rows == EXPECTED_ROWS[table]

    def test_applicant_key_is_unique_in_bronze(self, con):
        from credit_risk.data.bronze import bronze_relation

        rows, distinct = con.execute(
            "SELECT count(*), count(DISTINCT SK_ID_CURR) FROM "
            f"{bronze_relation('application_train')}"
        ).fetchone()
        assert rows == distinct

    def test_target_is_binary_with_the_known_event_rate(self, con):
        from credit_risk.data.bronze import bronze_relation

        values, rate = con.execute(
            "SELECT count(DISTINCT TARGET), avg(TARGET) FROM "
            f"{bronze_relation('application_train')}"
        ).fetchone()
        assert values == 2
        assert rate == pytest.approx(0.0807, abs=1e-4)

    def test_no_bronze_table_writes_into_the_legacy_zones(self):
        """Bronze lives in its own directory; V0 artefacts stay untouched."""
        assert PATHS.bronze.name == "bronze"
        assert not (PATHS.legacy_processed / "application_train.parquet").exists()
