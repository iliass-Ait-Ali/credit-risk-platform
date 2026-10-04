"""Silver zone: applicant-level history aggregates, computed in DuckDB SQL.

Each block in :data:`credit_risk.features.specs.SILVER_BLOCKS` becomes one
Parquet file keyed by ``SK_ID_CURR``. The SQL is generated from the feature
declarations, so a feature cannot exist in the data without also existing in the
availability matrix.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from credit_risk.config.paths import PATHS
from credit_risk.data.bronze import bronze_relation, quote_path
from credit_risk.features.specs import SILVER_BLOCKS, SilverBlock, all_features
from credit_risk.utils.hashing import file_digest
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

PARQUET_COMPRESSION = "zstd"


def silver_path(name: str) -> Path:
    """Location of a silver Parquet table."""
    return PATHS.silver / f"{name}.parquet"


def relations_for(block: SilverBlock) -> dict[str, str]:
    """Bronze relation expressions required by one block."""
    return {table: bronze_relation(table) for table in block.source_tables}


def block_sql(block: SilverBlock) -> str:
    """Rendered aggregation SQL for a block (also what the tests read)."""
    return block.build_sql(relations_for(block))


@dataclass(frozen=True)
class SilverResult:
    """Outcome of building one silver block."""

    block: str
    applicants: int
    applicants_in_population: int
    features: int
    dropped_features: int
    parquet_bytes: int
    seconds: float
    parquet_sha256: str
    coverage: float
    null_shares: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "block": self.block,
            "applicants": self.applicants,
            "applicants_in_population": self.applicants_in_population,
            "features": self.features,
            "dropped_features": self.dropped_features,
            "parquet_bytes": self.parquet_bytes,
            "seconds": round(self.seconds, 2),
            "parquet_sha256": self.parquet_sha256,
            "coverage": round(self.coverage, 6),
            "null_shares": self.null_shares,
        }


def build_silver_block(
    con: duckdb.DuckDBPyConnection,
    block: SilverBlock,
    *,
    population: int,
    population_relation: str,
    overwrite: bool = False,
) -> SilverResult:
    """Compute one applicant-level aggregate table and profile it.

    Aggregates are computed for **every** applicant present in the history
    tables, including the unlabelled ``application_test`` population, because the
    same features must be computable at scoring time. Coverage, however, is
    reported against the modelling population only: an applicant with no bureau
    file is legitimately absent, and the gold join must represent that absence
    explicitly rather than as zero.
    """
    path = silver_path(block.name)
    PATHS.ensure(PATHS.silver)
    started = time.time()

    if path.exists() and not overwrite:
        logger.info("silver/%s.parquet exists; profiling without rewriting", block.name)
    else:
        sql = block_sql(block)
        con.execute(
            f"COPY ({sql}) TO '{quote_path(path)}' "  # noqa: S608
            f"(FORMAT PARQUET, COMPRESSION {PARQUET_COMPRESSION})"
        )
        logger.info("wrote silver/%s.parquet", block.name)

    relation = f"read_parquet('{quote_path(path)}')"
    row = con.execute(f"SELECT count(*) FROM {relation}").fetchone()  # noqa: S608
    if row is None:
        raise RuntimeError(f"empty result for silver block {block.name}")
    applicants = int(row[0])

    covered_row = con.execute(
        f"SELECT count(*) FROM {relation} "  # noqa: S608
        f"WHERE SK_ID_CURR IN (SELECT SK_ID_CURR FROM {population_relation})"
    ).fetchone()
    covered = int(covered_row[0]) if covered_row else 0

    names = [feature.name for feature in block.kept]
    null_expr = ", ".join(f"(count(*) - count({name})) * 1.0 / count(*)" for name in names)
    shares = con.execute(f"SELECT {null_expr} FROM {relation}").fetchone()  # noqa: S608
    null_shares = {
        name: round(float(value), 6)
        for name, value in zip(names, shares or [], strict=True)
    }

    return SilverResult(
        block=block.name,
        applicants=applicants,
        applicants_in_population=covered,
        features=len(names),
        dropped_features=len(block.features) - len(names),
        parquet_bytes=path.stat().st_size,
        seconds=time.time() - started,
        parquet_sha256=file_digest(path),
        coverage=covered / population if population else float("nan"),
        null_shares=null_shares,
    )


def availability_matrix() -> pd.DataFrame:
    """The feature availability / leakage decision matrix (Phase 2.3)."""
    rows = [
        {
            "feature_name": feature.name,
            "source_table": " + ".join(block.source_tables),
            "definition": feature.definition,
            "aggregation": feature.aggregation,
            "availability_time": feature.availability,
            "potential_leakage": feature.leakage_risk,
            "decision": feature.decision,
            "reason": feature.reason,
        }
        for block in SILVER_BLOCKS
        for feature in block.features
    ]
    return pd.DataFrame(rows)


def feature_count_summary() -> dict[str, int]:
    features = all_features()
    return {
        "declared": len(features),
        "kept": sum(1 for feature in features if feature.decision == "KEEP"),
        "dropped": sum(1 for feature in features if feature.decision == "DROP"),
        "leakage_flagged": sum(1 for feature in features if feature.leakage_risk == "LEAKAGE"),
        "low_risk_flagged": sum(1 for feature in features if feature.leakage_risk == "LOW"),
    }
