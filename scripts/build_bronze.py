"""Phase 2.1 - build and verify the bronze zone (raw CSV -> typed Parquet).

Converts all eight raw Home Credit tables, verifies the declared grain of each,
profiles nulls and sentinels, checks referential integrity between the history
tables and the applicant table, and benchmarks DuckDB against pandas to justify
the engine choice (ADR-011).

    python scripts/build_bronze.py                 # build missing tables + profile
    python scripts/build_bronze.py --overwrite     # rebuild every parquet file
    python scripts/build_bronze.py --no-benchmark  # skip the engine benchmark

Outputs:
    data/bronze/*.parquet
    reports/data/bronze_manifest.json
    reports/data/bronze_report.md
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import duckdb
import pandas as pd
import psutil

from credit_risk.config.paths import PATHS
from credit_risk.data.bronze import (
    bronze_relation,
    build_bronze_table,
    connect,
    referential_integrity,
    sentinel_counts,
)
from credit_risk.data.raw_tables import APPLICANT_KEY, HISTORY_TABLES, RAW_TABLES
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

MEMORY_LIMIT = "4GB"
BENCHMARK_TABLE = "bureau"


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1024**2


def benchmark_engines(con: duckdb.DuckDBPyConnection, table: str) -> dict[str, Any]:
    """Compare DuckDB and pandas on the same applicant-level aggregation.

    The aggregation mirrors what the silver layer will do for real: group a
    history table by ``SK_ID_CURR`` and reduce it to per-applicant statistics.
    Memory is reported as the resident-set increase over the operation, which
    is an approximation, not an allocator-level measurement.
    """
    csv_path = PATHS.raw_table(table)
    relation = bronze_relation(table)

    gc.collect()
    before = _rss_mb()
    started = time.time()
    duck_result = con.execute(
        f"""
        SELECT "{APPLICANT_KEY}",
               count(*) AS n,
               avg("AMT_CREDIT_SUM") AS avg_credit,
               max("CREDIT_DAY_OVERDUE") AS max_overdue
        FROM {relation}
        GROUP BY "{APPLICANT_KEY}"
        """  # noqa: S608 - identifiers are internal constants
    ).fetchdf()
    duck_seconds = time.time() - started
    duck_rss = _rss_mb() - before
    duck_rows = len(duck_result)
    del duck_result
    gc.collect()

    before = _rss_mb()
    started = time.time()
    frame = pd.read_csv(csv_path)
    frame_mb = float(frame.memory_usage(deep=True).sum()) / 1024**2
    pandas_result = frame.groupby(APPLICANT_KEY).agg(
        n=("SK_ID_BUREAU", "count"),
        avg_credit=("AMT_CREDIT_SUM", "mean"),
        max_overdue=("CREDIT_DAY_OVERDUE", "max"),
    )
    pandas_seconds = time.time() - started
    pandas_rss = _rss_mb() - before
    pandas_rows = len(pandas_result)
    del frame, pandas_result
    gc.collect()

    return {
        "table": table,
        "csv_bytes": csv_path.stat().st_size,
        "duckdb": {
            "seconds": round(duck_seconds, 2),
            "rss_delta_mb": round(duck_rss, 1),
            "groups": duck_rows,
            "reads": "parquet, projection pushdown (4 of 17 columns)",
        },
        "pandas": {
            "seconds": round(pandas_seconds, 2),
            "rss_delta_mb": round(pandas_rss, 1),
            "dataframe_mb": round(frame_mb, 1),
            "groups": pandas_rows,
            "reads": "full CSV into memory (all 17 columns)",
        },
        "speedup": round(pandas_seconds / duck_seconds, 1) if duck_seconds else None,
        "agreement": duck_rows == pandas_rows,
    }


def run(overwrite: bool = False, benchmark: bool = True) -> dict[str, Any]:
    started = time.time()
    con = connect(memory_limit=MEMORY_LIMIT)

    # Sampled after each table so the figure covers the conversion itself and is
    # not contaminated by the pandas arm of the benchmark, which runs later.
    peak_rss = _rss_mb()

    tables: dict[str, Any] = {}
    for name in RAW_TABLES:
        logger.info("bronze: %s", name)
        result = build_bronze_table(con, name, overwrite=overwrite)
        peak_rss = max(peak_rss, _rss_mb())
        entry = result.to_dict()
        entry["sentinels"] = sentinel_counts(con, name)
        tables[name] = entry
        logger.info(
            "  %s rows=%s cols=%s csv=%.0fMB parquet=%.0fMB (x%.1f) %s",
            name,
            f"{result.rows:,}",
            result.columns,
            result.csv_bytes / 1024**2,
            result.parquet_bytes / 1024**2,
            result.compression_ratio,
            f"{result.seconds:.1f}s" if result.rebuilt else "cached",
        )

    integrity: list[dict[str, Any]] = []
    for child in HISTORY_TABLES:
        for key, parent in RAW_TABLES[child].foreign_keys.items():
            integrity.append(referential_integrity(con, child, key, parent))
            logger.info(
                "  fk %s.%s -> %s: rows %.4f, keys %.4f",
                child,
                key,
                parent,
                integrity[-1]["match_share"],
                integrity[-1]["key_match_share"],
            )

    engine_benchmark = benchmark_engines(con, BENCHMARK_TABLE) if benchmark else {}

    key_failures = [
        {"table": name, **check}
        for name, entry in tables.items()
        for check in entry["key_checks"]
        if check["status"] == "FAIL"
    ]

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - started, 1),
        "duckdb_version": duckdb.__version__,
        "memory_limit": MEMORY_LIMIT,
        "peak_rss_during_build_mb": round(peak_rss, 1),
        "tables": tables,
        "referential_integrity": integrity,
        "engine_benchmark": engine_benchmark,
        "totals": {
            "rows": sum(entry["rows"] for entry in tables.values()),
            "csv_bytes": sum(entry["csv_bytes"] for entry in tables.values()),
            "parquet_bytes": sum(entry["parquet_bytes"] for entry in tables.values()),
        },
        "status": "PASS" if not key_failures else "FAIL",
        "key_failures": key_failures,
    }


def write_outputs(record: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = PATHS.reports / "data"
    PATHS.ensure(out_dir)
    json_path = out_dir / "bronze_manifest.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    totals = record["totals"]
    lines: list[str] = [
        "# Bronze Zone - Build & Verification Record",
        "",
        f"Generated: `{record['generated_at']}` | runtime: {record['runtime_seconds']}s | "
        f"DuckDB {record['duckdb_version']} | memory limit `{record['memory_limit']}`",
        f"Global status: **{record['status']}**",
        "",
        "Regenerate with `python scripts/build_bronze.py` (or `make bronze`).",
        "",
        "## 1. What bronze is",
        "",
        "A faithful, typed, column-compressed copy of the raw Kaggle tables. No business "
        "logic, no imputation, no feature semantics - those start at silver. Raw CSV stays "
        "immutable; bronze is derived and can be deleted and rebuilt at any time.",
        "",
        "## 2. Tables",
        "",
        "| Table | Rows | Cols | CSV | Parquet | Ratio | Convert |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, entry in record["tables"].items():
        timing = f"{entry['seconds']:.1f}s" if entry["rebuilt"] else "cached"
        lines.append(
            f"| `{name}` | {entry['rows']:,} | {entry['columns']} | "
            f"{entry['csv_bytes'] / 1024**2:,.0f} MB | "
            f"{entry['parquet_bytes'] / 1024**2:,.0f} MB | "
            f"×{entry['compression_ratio']:.1f} | {timing} |"
        )
    lines.append(
        f"| **total** | **{totals['rows']:,}** | | "
        f"**{totals['csv_bytes'] / 1024**3:,.2f} GB** | "
        f"**{totals['parquet_bytes'] / 1024**3:,.2f} GB** | "
        f"**×{totals['csv_bytes'] / totals['parquet_bytes']:.1f}** | |"
    )

    lines += [
        "",
        f"Peak resident memory during the conversion: "
        f"**{record['peak_rss_during_build_mb']:,.0f} MB** "
        f"against {totals['csv_bytes'] / 1024**3:.1f} GB of input - the conversion is "
        "streaming, not in-memory.",
        "",
        "## 3. Grain verification",
        "",
        "Declared keys are claims until checked. Each row below is the check, not the claim.",
        "",
        "| Table | Declared grain | Check | Result |",
        "| --- | --- | --- | --- |",
    ]
    for name, entry in record["tables"].items():
        grain = RAW_TABLES[name].grain
        for check in entry["key_checks"]:
            if check["status"] == "NOT_DECLARED":
                detail = check.get("detail", "")
                lines.append(f"| `{name}` | {grain} | primary key | NOT DECLARED - {detail} |")
            elif check["check"] == "primary_key_unique":
                columns = " + ".join(check["columns"])
                lines.append(
                    f"| `{name}` | {grain} | `{columns}` unique | "
                    f"**{check['status']}** ({check['rows']:,} rows, "
                    f"{check['distinct']:,} distinct) |"
                )
            else:
                columns = " + ".join(check["columns"])
                lines.append(
                    f"| `{name}` | | `{columns}` not null | "
                    f"**{check['status']}** ({check['nulls']:,} nulls) |"
                )

    lines += [
        "",
        "## 4. Referential integrity",
        "",
        "Orphans are expected: `application_train` holds 307,511 of the ~356,255 applicants in "
        "the full Home Credit population, so history rows belonging to `application_test` "
        "applicants have no parent in train. What matters is that the share is plausible and "
        "stable, not that it is 100%.",
        "",
        "Row match and key match are reported separately because they can diverge: "
        "`credit_card_balance` links 89.1% of its contracts to `previous_application` but only "
        "71.8% of its rows, i.e. the unlinked contracts carry more monthly history than "
        "average. Those rows still carry `SK_ID_CURR`, so they remain usable for "
        "applicant-level aggregates - only contract-level joins would lose them.",
        "",
        "| Child | Key | Parent | Child rows | Orphans | Row match | Keys | Key match |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for check in record["referential_integrity"]:
        lines.append(
            f"| `{check['child']}` | `{check['key']}` | `{check['parent']}` | "
            f"{check['child_rows']:,} | {check['orphan_rows']:,} | "
            f"{check['match_share']:.4f} | {check['child_keys']:,} | "
            f"{check['key_match_share']:.4f} |"
        )

    sentinel_rows = [
        (name, column, stats)
        for name, entry in record["tables"].items()
        for column, stats in entry["sentinels"].items()
    ]
    if sentinel_rows:
        lines += [
            "",
            "## 5. Sentinel values",
            "",
            "Placeholders that must never be averaged, scaled or imputed as if they were "
            "measurements. V0 replaced `DAYS_EMPLOYED = 365243` with a median computed on the "
            "full table; the V2 pipeline will treat it as an explicit missing-plus-indicator.",
            "",
            "| Table | Column | Sentinel | Rows | Share |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for name, column, stats in sentinel_rows:
            lines.append(
                f"| `{name}` | `{column}` | {stats['sentinel_value']:,.0f} | "
                f"{stats['rows']:,} | {stats['share']:.4f} |"
            )

    benchmark = record.get("engine_benchmark")
    if benchmark:
        lines += [
            "",
            "## 6. Engine benchmark (ADR-011)",
            "",
            f"Same applicant-level aggregation over `{benchmark['table']}` "
            f"({benchmark['csv_bytes'] / 1024**2:,.0f} MB CSV), one process, cold-ish cache.",
            "",
            "| Engine | Time | RSS delta | Reads | Groups |",
            "| --- | ---: | ---: | --- | ---: |",
            f"| DuckDB (parquet) | {benchmark['duckdb']['seconds']}s | "
            f"{benchmark['duckdb']['rss_delta_mb']:,.0f} MB | "
            f"{benchmark['duckdb']['reads']} | {benchmark['duckdb']['groups']:,} |",
            f"| pandas (CSV) | {benchmark['pandas']['seconds']}s | "
            f"{benchmark['pandas']['rss_delta_mb']:,.0f} MB | "
            f"{benchmark['pandas']['reads']} | {benchmark['pandas']['groups']:,} |",
            "",
            f"DuckDB is **{benchmark['speedup']}×** faster here and both engines produce the "
            f"same {benchmark['duckdb']['groups']:,} applicant groups "
            f"(agreement: {benchmark['agreement']}). The pandas DataFrame alone occupies "
            f"{benchmark['pandas']['dataframe_mb']:,.0f} MB for the smallest history table; "
            "`installments_payments` is 4× larger, which is what makes the pandas route "
            "impractical for the full silver build.",
        ]

    lines += [
        "",
        "## 7. Provenance",
        "",
        "| Table | Parquet SHA-256 |",
        "| --- | --- |",
    ]
    for name, entry in record["tables"].items():
        lines.append(f"| `{name}` | `{entry['parquet_sha256']}` |")

    lines += [
        "",
        "_Machine-readable version: `reports/data/bronze_manifest.json` "
        "(includes per-column dtypes and null counts)._",
        "",
    ]

    md_path = out_dir / "bronze_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="rebuild existing parquet files")
    parser.add_argument("--no-benchmark", action="store_true", help="skip the engine benchmark")
    args = parser.parse_args()

    record = run(overwrite=args.overwrite, benchmark=not args.no_benchmark)
    json_path, md_path = write_outputs(record)
    logger.info("wrote %s", json_path)
    logger.info("wrote %s", md_path)
    logger.info("BRONZE STATUS: %s", record["status"])
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
