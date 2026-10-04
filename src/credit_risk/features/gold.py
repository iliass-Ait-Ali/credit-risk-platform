"""Gold zone: the model-ready applicant table.

Joins the application table to every silver history block, adding an explicit
``HAS_<BLOCK>_HISTORY`` indicator per block so that "no bureau file" is never
confused with "zero bureau balance" (ADR-015).

Nothing here imputes, encodes or scales: those are fitted statistics and belong
in the pipeline (Phase 4), where they can be fitted on training data only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from credit_risk.config.paths import PATHS
from credit_risk.data.bronze import bronze_relation, quote_path
from credit_risk.features.application import APPLICATION_FEATURES, application_select_sql
from credit_risk.features.silver import silver_path
from credit_risk.features.specs import SILVER_BLOCKS
from credit_risk.utils.hashing import file_digest
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

PARQUET_COMPRESSION = "zstd"
APPLICANT_KEY = "SK_ID_CURR"
TARGET = "TARGET"


def gold_path(name: str = "application_features") -> Path:
    """Location of a gold Parquet table."""
    return PATHS.gold / f"{name}.parquet"


def history_indicator(block_name: str) -> str:
    return f"HAS_{block_name.upper()}_HISTORY"


def build_gold_sql(source: str = "application_train") -> str:
    """Render the gold join.

    Every silver block is LEFT JOINed, so an applicant without history keeps its
    row and receives NULLs plus a zero indicator.
    """
    base = application_select_sql(bronze_relation(source))

    joins: list[str] = []
    projections: list[str] = ["base.*"]
    for block in SILVER_BLOCKS:
        alias = "s_" + block.name.lower()
        relation = "read_parquet('" + quote_path(silver_path(block.name)) + "')"
        # USING() would fold the key column away and lose the "did this applicant
        # appear at all" signal, so the join is explicit and the key stays visible.
        joins.append(
            f"LEFT JOIN {relation} AS {alias} "
            f"ON base.{APPLICANT_KEY} = {alias}.{APPLICANT_KEY}"
        )
        projections.append(
            f"CAST({alias}.{APPLICANT_KEY} IS NOT NULL AS INTEGER) AS "
            + history_indicator(block.name)
        )
        projections.append(f"{alias}.* EXCLUDE ({APPLICANT_KEY})")

    projection_sql = ",\n       ".join(projections)
    join_sql = "\n".join(joins)
    return f"SELECT {projection_sql}\nFROM ({base}) AS base\n{join_sql}"


@dataclass(frozen=True)
class GoldResult:
    """Outcome of building the gold table."""

    rows: int
    columns: int
    application_columns: int
    derived_columns: int
    history_columns: int
    indicator_columns: int
    parquet_bytes: int
    seconds: float
    parquet_sha256: str
    event_rate: float
    history_coverage: dict[str, float]
    null_shares: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "columns": self.columns,
            "application_columns": self.application_columns,
            "derived_columns": self.derived_columns,
            "history_columns": self.history_columns,
            "indicator_columns": self.indicator_columns,
            "parquet_bytes": self.parquet_bytes,
            "seconds": round(self.seconds, 2),
            "parquet_sha256": self.parquet_sha256,
            "event_rate": self.event_rate,
            "history_coverage": self.history_coverage,
            "null_shares": self.null_shares,
        }


def build_gold(
    con: duckdb.DuckDBPyConnection,
    *,
    source: str = "application_train",
    name: str = "application_features",
    overwrite: bool = False,
) -> GoldResult:
    """Materialise and profile the gold applicant table."""
    path = gold_path(name)
    PATHS.ensure(PATHS.gold)
    started = time.time()
    with_target = source == "application_train"

    if path.exists() and not overwrite:
        logger.info("gold/%s.parquet exists; profiling without rewriting", name)
    else:
        sql = build_gold_sql(source=source)
        con.execute(
            f"COPY ({sql}) TO '{quote_path(path)}' "  # noqa: S608
            f"(FORMAT PARQUET, COMPRESSION {PARQUET_COMPRESSION})"
        )
        logger.info("wrote gold/%s.parquet", name)

    relation = f"read_parquet('{quote_path(path)}')"
    schema = con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()  # noqa: S608
    columns = [str(row[0]) for row in schema]

    row = con.execute(
        f"SELECT count(*), avg({TARGET}) FROM {relation}"  # noqa: S608
        if with_target
        else f"SELECT count(*), NULL FROM {relation}"  # noqa: S608
    ).fetchone()
    if row is None:
        raise RuntimeError("gold table produced no rows")
    rows, event_rate = int(row[0]), float(row[1] or 0.0)

    indicators = [history_indicator(block.name) for block in SILVER_BLOCKS]
    coverage_expr = ", ".join(f"avg({name})" for name in indicators)
    coverage_row = con.execute(f"SELECT {coverage_expr} FROM {relation}").fetchone()  # noqa: S608
    history_coverage = {
        name: round(float(value), 6)
        for name, value in zip(indicators, coverage_row or [], strict=True)
    }

    null_expr = ", ".join(f'(count(*) - count("{c}")) * 1.0 / count(*)' for c in columns)
    null_row = con.execute(f"SELECT {null_expr} FROM {relation}").fetchone()  # noqa: S608
    null_shares = {
        column: round(float(value), 6)
        for column, value in zip(columns, null_row or [], strict=True)
    }

    derived = {f.name for f in APPLICATION_FEATURES if f.decision == "KEEP"}
    history = {f.name for block in SILVER_BLOCKS for f in block.kept}
    indicator_set = set(indicators)
    application = [
        c for c in columns if c not in derived | history | indicator_set
    ]

    return GoldResult(
        rows=rows,
        columns=len(columns),
        application_columns=len(application),
        derived_columns=len(derived & set(columns)),
        history_columns=len(history & set(columns)),
        indicator_columns=len(indicator_set & set(columns)),
        parquet_bytes=path.stat().st_size,
        seconds=time.time() - started,
        parquet_sha256=file_digest(path),
        event_rate=event_rate,
        history_coverage=history_coverage,
        null_shares=null_shares,
    )
