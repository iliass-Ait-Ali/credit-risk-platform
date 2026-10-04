"""Bronze zone: raw CSV -> typed, compressed Parquet, plus a verified profile.

Nothing here interprets the business meaning of a column; bronze is purely a
faithful, efficiently stored copy of raw. Feature semantics start at silver.

DuckDB does the work out of core (ADR-011): the six history tables total ~2.4 GB
of CSV and are never fully materialised in Python memory.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from credit_risk.config.paths import PATHS
from credit_risk.data.raw_tables import RAW_TABLES, SENTINELS, RawTableSpec
from credit_risk.utils.hashing import file_digest
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

PARQUET_COMPRESSION = "zstd"


def connect(memory_limit: str = "4GB", threads: int | None = None) -> duckdb.DuckDBPyConnection:
    """Open an in-process DuckDB connection with a bounded memory budget.

    The limit is deliberately small: it proves the build is out-of-core rather
    than "it fitted in RAM this time".
    """
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit='{memory_limit}'")
    if threads is not None:
        con.execute(f"SET threads={threads}")
    return con


def quote_path(path: Path) -> str:
    """Render a path for a DuckDB string literal (forward slashes, escaped quotes)."""
    return str(path).replace("\\", "/").replace("'", "''")


_quote = quote_path


def _fetch_one(con: duckdb.DuckDBPyConnection, sql: str) -> tuple[Any, ...]:
    """Run a scalar/aggregate query that must return exactly one row."""
    row = con.execute(sql).fetchone()
    if row is None:
        raise RuntimeError(f"query returned no rows: {sql}")
    return row


def bronze_path(name: str) -> Path:
    """Location of a bronze Parquet table."""
    return PATHS.bronze / f"{name}.parquet"


def bronze_relation(name: str) -> str:
    """SQL expression reading a bronze table."""
    path = bronze_path(name)
    if not path.exists():
        raise FileNotFoundError(f"bronze table not built: {path}")
    return f"read_parquet('{_quote(path)}')"


def read_csv_expr(name: str) -> str:
    """SQL expression reading a raw table with full-file type inference."""
    path = PATHS.raw_table(name)
    if not path.exists():
        raise FileNotFoundError(f"raw table not found: {path}")
    # sample_size=-1 -> infer from the whole file; a 1,000-row sample mistypes
    # sparse columns such as bureau_balance.STATUS.
    return f"read_csv('{_quote(path)}', sample_size=-1, header=true)"


@dataclass(frozen=True)
class BronzeResult:
    """Outcome of converting one raw table."""

    table: str
    rows: int
    columns: int
    csv_bytes: int
    parquet_bytes: int
    seconds: float
    rebuilt: bool
    parquet_sha256: str
    key_checks: list[dict[str, Any]]
    null_counts: dict[str, int]
    dtypes: dict[str, str]

    @property
    def compression_ratio(self) -> float:
        return self.csv_bytes / self.parquet_bytes if self.parquet_bytes else float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "table": self.table,
            "rows": self.rows,
            "columns": self.columns,
            "csv_bytes": self.csv_bytes,
            "parquet_bytes": self.parquet_bytes,
            "compression_ratio": round(self.compression_ratio, 2),
            "seconds": round(self.seconds, 2),
            "rebuilt": self.rebuilt,
            "parquet_sha256": self.parquet_sha256,
            "key_checks": self.key_checks,
            "null_counts": self.null_counts,
            "dtypes": self.dtypes,
        }


def verify_keys(
    con: duckdb.DuckDBPyConnection, spec: RawTableSpec, relation: str
) -> list[dict[str, Any]]:
    """Check the declared grain against the data.

    Returns one record per check with ``status`` in {PASS, FAIL, NOT_DECLARED}.
    Declared keys are *claims*; this is where they become evidence.
    """
    checks: list[dict[str, Any]] = []
    if not spec.primary_key:
        checks.append(
            {
                "check": "primary_key",
                "columns": None,
                "status": "NOT_DECLARED",
                "detail": spec.notes or "no natural primary key declared",
            }
        )
        return checks

    columns = ", ".join(f'"{column}"' for column in spec.primary_key)
    null_predicate = " OR ".join(f'"{column}" IS NULL' for column in spec.primary_key)
    rows, distinct, nulls = _fetch_one(
        con,
        f"SELECT count(*), count(DISTINCT ({columns})), "  # noqa: S608 - identifiers are internal
        f"count(*) FILTER (WHERE {null_predicate}) "
        f"FROM {relation}",
    )
    checks.append(
        {
            "check": "primary_key_unique",
            "columns": list(spec.primary_key),
            "rows": int(rows),
            "distinct": int(distinct),
            "status": "PASS" if rows == distinct else "FAIL",
        }
    )
    checks.append(
        {
            "check": "primary_key_not_null",
            "columns": list(spec.primary_key),
            "nulls": int(nulls),
            "status": "PASS" if nulls == 0 else "FAIL",
        }
    )
    return checks


def build_bronze_table(
    con: duckdb.DuckDBPyConnection,
    name: str,
    *,
    overwrite: bool = False,
) -> BronzeResult:
    """Convert one raw CSV table to Parquet and profile it."""
    spec = RAW_TABLES[name]
    csv_path = PATHS.raw_table(name)
    parquet_path = bronze_path(name)
    PATHS.ensure(PATHS.bronze)

    started = time.time()
    source = read_csv_expr(name)

    rebuilt = overwrite or not parquet_path.exists()
    if not rebuilt:
        logger.info("bronze/%s.parquet exists; profiling without rewriting", name)
    else:
        con.execute(
            f"COPY (SELECT * FROM {source}) TO '{_quote(parquet_path)}' "  # noqa: S608
            f"(FORMAT PARQUET, COMPRESSION {PARQUET_COMPRESSION})"
        )
        logger.info("wrote bronze/%s.parquet", name)

    relation = f"read_parquet('{_quote(parquet_path)}')"
    schema = con.execute(
        f"SELECT column_name, column_type FROM (DESCRIBE SELECT * FROM {relation})"  # noqa: S608
    ).fetchall()
    dtypes = {str(column): str(dtype) for column, dtype in schema}

    (rows,) = _fetch_one(con, f"SELECT count(*) FROM {relation}")  # noqa: S608
    null_expr = ", ".join(f'count(*) - count("{column}")' for column in dtypes)
    null_values = _fetch_one(con, f"SELECT {null_expr} FROM {relation}")  # noqa: S608
    null_counts = {
        column: int(value) for column, value in zip(dtypes, null_values, strict=True)
    }

    return BronzeResult(
        table=name,
        rows=int(rows),
        columns=len(dtypes),
        csv_bytes=csv_path.stat().st_size,
        parquet_bytes=parquet_path.stat().st_size,
        seconds=time.time() - started,
        rebuilt=rebuilt,
        parquet_sha256=file_digest(parquet_path),
        key_checks=verify_keys(con, spec, relation),
        null_counts=null_counts,
        dtypes=dtypes,
    )


def sentinel_counts(con: duckdb.DuckDBPyConnection, name: str) -> dict[str, dict[str, float]]:
    """Count rows carrying each declared sentinel value in a bronze table."""
    declared = SENTINELS.get(name)
    if not declared:
        return {}
    parquet_path = bronze_path(name)
    relation = f"read_parquet('{_quote(parquet_path)}')"
    result: dict[str, dict[str, float]] = {}
    for column, value in declared.items():
        (rows, hits) = _fetch_one(
            con,
            f'SELECT count(*), count(*) FILTER (WHERE "{column}" = {value}) FROM {relation}',  # noqa: S608
        )
        result[column] = {
            "sentinel_value": value,
            "rows": int(hits),
            "share": float(hits) / rows if rows else float("nan"),
        }
    return result


def referential_integrity(
    con: duckdb.DuckDBPyConnection, child: str, key: str, parent: str
) -> dict[str, Any]:
    """Share of child rows whose foreign key exists in the parent table.

    Orphans are expected here: ``application_train`` is only 307,511 of the
    356,255 applicants in the full Home Credit population, so history rows
    belonging to ``application_test`` applicants have no parent in train.
    """
    child_relation = bronze_relation(child)
    parent_relation = bronze_relation(parent)
    present = f'c."{key}" IN (SELECT "{key}" FROM {parent_relation})'
    total, matched, keys, matched_keys = _fetch_one(
        con,
        f"SELECT count(*), count(*) FILTER (WHERE {present}), "  # noqa: S608
        f'count(DISTINCT c."{key}"), '
        f'count(DISTINCT c."{key}") FILTER (WHERE {present}) '
        f"FROM {child_relation} AS c",
    )
    return {
        "child": child,
        "parent": parent,
        "key": key,
        "child_rows": int(total),
        "matched_rows": int(matched),
        "orphan_rows": int(total) - int(matched),
        "match_share": float(matched) / total if total else float("nan"),
        "child_keys": int(keys),
        "matched_keys": int(matched_keys),
        "key_match_share": float(matched_keys) / keys if keys else float("nan"),
    }
