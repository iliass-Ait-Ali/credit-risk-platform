"""Contract declarations and the runner, exercised on fixture tables.

The runner must genuinely fail on bad data — a validation layer that only ever
returns PASS is worse than none, because it manufactures false confidence.
"""

from __future__ import annotations

import pytest

duckdb = pytest.importorskip("duckdb")

from credit_risk.validation.contracts import (  # noqa: E402
    CONTRACTS,
    FORBIDDEN_IN_FEATURES,
    GOLD_CONTRACT,
    SCORING_CONTRACT,
    ColumnContract,
    TableContract,
)
from credit_risk.validation.runner import (  # noqa: E402
    failures,
    run_contract,
    summarise,
)


@pytest.fixture
def con():
    connection = duckdb.connect()
    yield connection
    connection.close()


TOY = TableContract(
    name="toy",
    primary_key=("id",),
    columns=(
        ColumnContract(name="id", kind="integer", nullable=False, unique=True),
        ColumnContract(name="score", kind="numeric", minimum=0, maximum=1),
        ColumnContract(name="grade", kind="categorical", allowed=("A", "B")),
        ColumnContract(name="ratio", kind="numeric", max_null_share=0.25),
        ColumnContract(name="absent", kind="numeric", required=False),
    ),
    expected_rows=4,
    expected_columns=4,
    forbidden_columns=("label",),
    finite_columns=("ratio",),
)


def toy_relation(rows: str) -> str:
    return f"(SELECT * FROM (VALUES {rows}) AS t(id, score, grade, ratio))"


class TestDeclarations:
    def test_gold_and_scoring_contracts_are_registered(self):
        assert set(CONTRACTS) == {"application_features", "application_scoring"}

    def test_scoring_contract_has_no_target(self):
        assert SCORING_CONTRACT.column("TARGET") is None
        assert "TARGET" in SCORING_CONTRACT.forbidden_columns

    def test_gold_contract_requires_the_target(self):
        target = GOLD_CONTRACT.column("TARGET")
        assert target is not None
        assert target.nullable is False
        assert (target.minimum, target.maximum) == (0, 1)

    def test_identifier_is_declared_unique_and_not_null(self):
        key = GOLD_CONTRACT.column("SK_ID_CURR")
        assert key is not None
        assert key.unique and not key.nullable

    def test_dropped_feature_is_forbidden_in_both_tables(self):
        assert "BUREAU_DAYS_CREDIT_UPDATE_MAX" in GOLD_CONTRACT.forbidden_columns
        assert "BUREAU_DAYS_CREDIT_UPDATE_MAX" in SCORING_CONTRACT.forbidden_columns
        assert "BUREAU_DAYS_CREDIT_UPDATE_MAX" in FORBIDDEN_IN_FEATURES

    def test_relative_day_offsets_are_capped_at_zero(self):
        """A positive offset would mean the field was recorded after the application."""
        for name in ("DAYS_BIRTH", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH"):
            column = GOLD_CONTRACT.column(name)
            assert column is not None and column.maximum == 0, name
        previous = GOLD_CONTRACT.column("PREV_DAYS_DECISION_MAX")
        assert previous is not None and previous.maximum == -1

    def test_employment_years_cannot_be_a_millennium(self):
        """The check that would have caught V0's sentinel handling."""
        column = GOLD_CONTRACT.column("EMPLOYED_YEARS")
        assert column is not None and column.maximum == 100

    def test_utilisation_has_no_zero_floor_and_says_why(self):
        """Negative utilisation is real: 2,345 card-months are overpaid."""
        column = GOLD_CONTRACT.column("CC_UTILISATION_MEAN")
        assert column is not None
        assert column.minimum is None
        assert "overpaid" in column.note

    def test_no_duplicate_column_contracts(self):
        for contract in (GOLD_CONTRACT, SCORING_CONTRACT):
            names = [column.name for column in contract.columns]
            assert len(names) == len(set(names)), contract.name


class TestRunnerOnCleanData:
    @pytest.fixture
    def results(self, con):
        relation = toy_relation(
            "(1, 0.10, 'A', 1.0), (2, 0.50, 'B', 2.0), "
            "(3, 0.90, 'A', NULL), (4, 0.20, 'B', 3.0)"
        )
        return run_contract(con, relation, TOY)

    def test_everything_passes(self, results):
        assert not failures(results)

    def test_optional_missing_column_is_skipped_not_failed(self, results):
        skipped = [r for r in results if r.column == "absent"]
        assert len(skipped) == 1
        assert skipped[0].status == "SKIP"

    def test_summary_counts_add_up(self, results):
        counts = summarise(results)
        assert counts["PASS"] + counts["FAIL"] + counts["SKIP"] == len(results)


class TestRunnerCatchesBadData:
    """Each case breaks exactly one invariant; the runner must flag that one."""

    def _check(self, con, rows, name):
        results = run_contract(con, toy_relation(rows), TOY)
        return [r.check for r in failures(results)], results

    def test_duplicate_primary_key(self, con):
        checks, _ = self._check(
            con,
            "(1, 0.1, 'A', 1.0), (1, 0.2, 'B', 1.0), (3, 0.3, 'A', 1.0), (4, 0.4, 'B', 1.0)",
            "id",
        )
        assert "primary_key_unique" in checks
        assert "unique" in checks

    def test_value_above_maximum(self, con):
        checks, results = self._check(
            con,
            "(1, 1.4, 'A', 1.0), (2, 0.2, 'B', 1.0), (3, 0.3, 'A', 1.0), (4, 0.4, 'B', 1.0)",
            "score",
        )
        assert "maximum" in checks
        breach = next(r for r in failures(results) if r.check == "maximum")
        assert breach.observed == 1

    def test_value_below_minimum(self, con):
        checks, _ = self._check(
            con,
            "(1, -0.1, 'A', 1.0), (2, 0.2, 'B', 1.0), (3, 0.3, 'A', 1.0), (4, 0.4, 'B', 1.0)",
            "score",
        )
        assert "minimum" in checks

    def test_unseen_category(self, con):
        checks, results = self._check(
            con,
            "(1, 0.1, 'Z', 1.0), (2, 0.2, 'B', 1.0), (3, 0.3, 'A', 1.0), (4, 0.4, 'B', 1.0)",
            "grade",
        )
        assert "allowed_values" in checks
        breach = next(r for r in failures(results) if r.check == "allowed_values")
        assert breach.observed == ["Z"]

    def test_null_in_a_non_nullable_column(self, con):
        checks, _ = self._check(
            con,
            "(NULL, 0.1, 'A', 1.0), (2, 0.2, 'B', 1.0), (3, 0.3, 'A', 1.0), (4, 0.4, 'B', 1.0)",
            "id",
        )
        assert "not_null" in checks

    def test_null_budget_exceeded(self, con):
        checks, _ = self._check(
            con,
            "(1, 0.1, 'A', NULL), (2, 0.2, 'B', NULL), (3, 0.3, 'A', 1.0), (4, 0.4, 'B', 1.0)",
            "ratio",
        )
        assert "max_null_share" in checks

    def test_infinite_value(self, con):
        checks, _ = self._check(
            con,
            "(1, 0.1, 'A', 1.0/0), (2, 0.2, 'B', 1.0), (3, 0.3, 'A', 1.0), (4, 0.4, 'B', 1.0)",
            "ratio",
        )
        assert "finite" in checks

    def test_wrong_row_count(self, con):
        checks, _ = self._check(con, "(1, 0.1, 'A', 1.0), (2, 0.2, 'B', 1.0)", "rows")
        assert "row_count" in checks

    def test_forbidden_column_present(self, con):
        relation = (
            "(SELECT * FROM (VALUES (1, 0.1, 'A', 1.0, 0), (2, 0.2, 'B', 1.0, 1), "
            "(3, 0.3, 'A', 1.0, 0), (4, 0.4, 'B', 1.0, 1)) "
            "AS t(id, score, grade, ratio, label))"
        )
        results = run_contract(con, relation, TOY)
        checks = [r.check for r in failures(results)]
        assert "forbidden_column_absent" in checks
