"""Execute data contracts against a table and report every violation.

Each contract statement becomes one SQL predicate; the runner counts the rows
that break it. A breach is a ``FAIL`` with the offending count attached, never a
printed warning.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import duckdb

from credit_risk.validation.contracts import ColumnContract, TableContract


@dataclass(frozen=True)
class CheckResult:
    """One executed contract statement."""

    table: str
    column: str | None
    check: str
    status: str
    observed: Any = None
    expected: Any = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fetch(con: duckdb.DuckDBPyConnection, sql: str) -> tuple[Any, ...]:
    row = con.execute(sql).fetchone()
    if row is None:
        raise RuntimeError(f"query returned no rows: {sql}")
    return row


def table_columns(con: duckdb.DuckDBPyConnection, relation: str) -> list[str]:
    return [str(row[0]) for row in con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()]


def _check_column(
    con: duckdb.DuckDBPyConnection,
    relation: str,
    contract: TableContract,
    column: ColumnContract,
    present: set[str],
    rows: int,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    name = column.name

    if name not in present:
        status = "FAIL" if column.required else "SKIP"
        results.append(
            CheckResult(
                table=contract.name,
                column=name,
                check="column_present",
                status=status,
                observed="missing",
                detail=column.note,
            )
        )
        return results

    quoted = f'"{name}"'
    nulls = int(_fetch(con, f"SELECT count(*) - count({quoted}) FROM {relation}")[0])  # noqa: S608

    if not column.nullable:
        results.append(
            CheckResult(
                table=contract.name,
                column=name,
                check="not_null",
                status="PASS" if nulls == 0 else "FAIL",
                observed=nulls,
                expected=0,
            )
        )
    if column.max_null_share is not None:
        share = nulls / rows if rows else 0.0
        results.append(
            CheckResult(
                table=contract.name,
                column=name,
                check="max_null_share",
                status="PASS" if share <= column.max_null_share else "FAIL",
                observed=round(share, 6),
                expected=column.max_null_share,
            )
        )
    if column.unique:
        distinct = int(_fetch(con, f"SELECT count(DISTINCT {quoted}) FROM {relation}")[0])  # noqa: S608
        results.append(
            CheckResult(
                table=contract.name,
                column=name,
                check="unique",
                status="PASS" if distinct == rows else "FAIL",
                observed=distinct,
                expected=rows,
            )
        )
    if column.minimum is not None:
        breaches = int(
            _fetch(con, f"SELECT count(*) FROM {relation} WHERE {quoted} < {column.minimum}")[0]  # noqa: S608
        )
        results.append(
            CheckResult(
                table=contract.name,
                column=name,
                check="minimum",
                status="PASS" if breaches == 0 else "FAIL",
                observed=breaches,
                expected=f">= {column.minimum}",
            )
        )
    if column.maximum is not None:
        breaches = int(
            _fetch(con, f"SELECT count(*) FROM {relation} WHERE {quoted} > {column.maximum}")[0]  # noqa: S608
        )
        results.append(
            CheckResult(
                table=contract.name,
                column=name,
                check="maximum",
                status="PASS" if breaches == 0 else "FAIL",
                observed=breaches,
                expected=f"<= {column.maximum}",
            )
        )
    if column.allowed is not None:
        values = ", ".join("'" + value.replace("'", "''") + "'" for value in column.allowed)
        unexpected = con.execute(
            f"SELECT DISTINCT {quoted} FROM {relation} "  # noqa: S608
            f"WHERE {quoted} IS NOT NULL AND {quoted} NOT IN ({values})"
        ).fetchall()
        results.append(
            CheckResult(
                table=contract.name,
                column=name,
                check="allowed_values",
                status="PASS" if not unexpected else "FAIL",
                observed=[row[0] for row in unexpected] or None,
                expected=list(column.allowed),
            )
        )
    return results


def run_contract(
    con: duckdb.DuckDBPyConnection, relation: str, contract: TableContract
) -> list[CheckResult]:
    """Execute every statement in ``contract`` against ``relation``."""
    present = set(table_columns(con, relation))
    rows = int(_fetch(con, f"SELECT count(*) FROM {relation}")[0])  # noqa: S608
    results: list[CheckResult] = []

    results.append(
        CheckResult(
            table=contract.name,
            column=None,
            check="row_count",
            status="PASS"
            if contract.expected_rows is None or rows == contract.expected_rows
            else "FAIL",
            observed=rows,
            expected=contract.expected_rows,
        )
    )
    results.append(
        CheckResult(
            table=contract.name,
            column=None,
            check="column_count",
            status="PASS"
            if contract.expected_columns is None or len(present) == contract.expected_columns
            else "FAIL",
            observed=len(present),
            expected=contract.expected_columns,
        )
    )

    key_columns = ", ".join(f'"{name}"' for name in contract.primary_key)
    distinct_keys = int(
        _fetch(con, f"SELECT count(DISTINCT ({key_columns})) FROM {relation}")[0]  # noqa: S608
    )
    results.append(
        CheckResult(
            table=contract.name,
            column="+".join(contract.primary_key),
            check="primary_key_unique",
            status="PASS" if distinct_keys == rows else "FAIL",
            observed=distinct_keys,
            expected=rows,
        )
    )

    for forbidden in contract.forbidden_columns:
        results.append(
            CheckResult(
                table=contract.name,
                column=forbidden,
                check="forbidden_column_absent",
                status="PASS" if forbidden not in present else "FAIL",
                observed="present" if forbidden in present else "absent",
                expected="absent",
                detail="dropped on availability grounds or is the label itself",
            )
        )

    for column in contract.finite_columns:
        if column not in present:
            continue
        infinite = int(
            _fetch(
                con,
                f'SELECT count(*) FROM {relation} WHERE isinf("{column}")',  # noqa: S608
            )[0]
        )
        results.append(
            CheckResult(
                table=contract.name,
                column=column,
                check="finite",
                status="PASS" if infinite == 0 else "FAIL",
                observed=infinite,
                expected=0,
                detail="a ratio without a nullif guard shows up here",
            )
        )

    for column in contract.columns:
        results.extend(_check_column(con, relation, contract, column, present, rows))

    return results


def summarise(results: list[CheckResult]) -> dict[str, int]:
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    return counts


def failures(results: list[CheckResult]) -> list[CheckResult]:
    return [result for result in results if result.status == "FAIL"]
