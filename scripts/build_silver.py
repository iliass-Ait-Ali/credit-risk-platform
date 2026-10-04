"""Phase 2.2/2.3 - build applicant-level history aggregates and the leakage matrix.

Turns the six relational history tables that V0 never opened into applicant-level
features, and writes the feature availability matrix that records, for every
feature, whether its inputs existed at scoring time.

    python scripts/build_silver.py              # build missing blocks + profile
    python scripts/build_silver.py --overwrite  # recompute every block

Outputs:
    data/silver/*.parquet
    reports/feature_availability_matrix.csv
    reports/data/silver_manifest.json
    reports/data/silver_report.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import duckdb
import psutil

from credit_risk.config.paths import PATHS
from credit_risk.data.bronze import bronze_relation, connect
from credit_risk.features.silver import (
    availability_matrix,
    block_sql,
    build_silver_block,
    feature_count_summary,
)
from credit_risk.features.specs import SILVER_BLOCKS
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

MEMORY_LIMIT = "4GB"


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1024**2


def applicant_population(con: duckdb.DuckDBPyConnection) -> int:
    row = con.execute(
        f"SELECT count(*) FROM {bronze_relation('application_train')}"  # noqa: S608
    ).fetchone()
    if row is None:
        raise RuntimeError("could not count the applicant population")
    return int(row[0])


def run(overwrite: bool = False) -> dict[str, Any]:
    started = time.time()
    con = connect(memory_limit=MEMORY_LIMIT)
    peak_rss = _rss_mb()

    population_relation = bronze_relation("application_train")
    population = applicant_population(con)
    logger.info("applicant population (application_train): %s", f"{population:,}")

    blocks: dict[str, Any] = {}
    for block in SILVER_BLOCKS:
        logger.info("silver: %s", block.name)
        result = build_silver_block(
            con,
            block,
            population=population,
            population_relation=population_relation,
            overwrite=overwrite,
        )
        peak_rss = max(peak_rss, _rss_mb())
        entry = result.to_dict()
        entry["sql"] = block_sql(block)
        entry["source_tables"] = list(block.source_tables)
        blocks[block.name] = entry
        logger.info(
            "  %s rows=%s in-population=%s coverage=%.4f features=%s (%s dropped) %.1fs",
            block.name,
            f"{result.applicants:,}",
            f"{result.applicants_in_population:,}",
            result.coverage,
            result.features,
            result.dropped_features,
            result.seconds,
        )

    summary = feature_count_summary()
    built = sum(entry["features"] for entry in blocks.values())
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - started, 1),
        "duckdb_version": duckdb.__version__,
        "memory_limit": MEMORY_LIMIT,
        "peak_rss_during_build_mb": round(peak_rss, 1),
        "applicant_population": population,
        "feature_summary": summary,
        "blocks": blocks,
        "totals": {
            "features_kept": sum(entry["features"] for entry in blocks.values()),
            "parquet_bytes": sum(entry["parquet_bytes"] for entry in blocks.values()),
        },
        "status": "PASS" if summary["kept"] == built else "FAIL",
    }


def write_outputs(record: dict[str, Any]) -> tuple[Path, Path, Path]:
    out_dir = PATHS.reports / "data"
    PATHS.ensure(out_dir)

    matrix = availability_matrix()
    matrix_path = PATHS.reports / "feature_availability_matrix.csv"
    matrix.to_csv(matrix_path, index=False, encoding="utf-8")

    json_path = out_dir / "silver_manifest.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    summary = record["feature_summary"]
    population = record["applicant_population"]
    dropped = matrix[matrix["decision"] == "DROP"]
    flagged = matrix[matrix["potential_leakage"] != "NONE"]

    lines: list[str] = [
        "# Silver Zone - Applicant History Aggregates",
        "",
        f"Generated: `{record['generated_at']}` | runtime: {record['runtime_seconds']}s | "
        f"DuckDB {record['duckdb_version']} | peak RSS "
        f"{record['peak_rss_during_build_mb']:,.0f} MB",
        f"Global status: **{record['status']}**",
        "",
        "Regenerate with `python scripts/build_silver.py` (or `make silver`).",
        "",
        "## 1. What changed relative to V0",
        "",
        "V0 read exactly one table (`application_train`) and ignored 2.4 GB of relational "
        "history. This layer reduces all six history tables to applicant-level features keyed "
        f"by `SK_ID_CURR`: **{summary['kept']} features** across "
        f"**{len(record['blocks'])} blocks**, declared and computed from a single source of "
        "truth so the data and its documentation cannot diverge.",
        "",
        "## 2. Blocks",
        "",
        "| Block | Source tables | Rows | In modelling population | Coverage | Features | "
        "Parquet | Build |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, entry in record["blocks"].items():
        lines.append(
            f"| `{name}` | {', '.join(entry['source_tables'])} | {entry['applicants']:,} | "
            f"{entry['applicants_in_population']:,} | "
            f"{entry['coverage']:.1%} | {entry['features']} | "
            f"{entry['parquet_bytes'] / 1024**2:,.1f} MB | {entry['seconds']:.1f}s |"
        )
    lines += [
        "",
        f"Aggregates are computed for every applicant found in the history tables - including "
        f"the unlabelled `application_test` population, since the same features must be "
        f"computable at scoring time - so *Rows* exceeds the modelling population. *Coverage* "
        f"is the share of the **{population:,}** `application_train` applicants that have any "
        f"row in the block. It is deliberately below 100%: an applicant with no bureau file or "
        f"no prior contract simply has no row here. The gold join must represent that absence "
        f"explicitly - imputing zero would assert 'never delinquent' about someone with no "
        f"history at all.",
        "",
        "## 3. Feature availability matrix (leakage control)",
        "",
        f"Every declared feature carries an availability decision. "
        f"**{summary['declared']} declared → {summary['kept']} kept, "
        f"{summary['dropped']} dropped.** Full matrix: "
        "`reports/feature_availability_matrix.csv`.",
        "",
        "| Risk | Features |",
        "| --- | ---: |",
        f"| NONE - inputs strictly predate the application | "
        f"{summary['declared'] - summary['low_risk_flagged'] - summary['leakage_flagged']} |",
        f"| LOW - reviewed, documented, kept | {summary['low_risk_flagged']} |",
        f"| LEAKAGE - inputs can post-date the application | {summary['leakage_flagged']} |",
        "",
    ]

    if len(dropped):
        lines += [
            "### Dropped features",
            "",
            "Declared here rather than silently omitted, so the decision is auditable:",
            "",
            "| Feature | Source | Why it was dropped |",
            "| --- | --- | --- |",
        ]
        for _, row in dropped.iterrows():
            lines.append(
                f"| `{row['feature_name']}` | {row['source_table']} | {row['reason']} |"
            )
        lines.append("")

    low = flagged[flagged["potential_leakage"] == "LOW"]
    if len(low):
        lines += [
            "### Kept but flagged LOW",
            "",
            "| Feature | Why it is not a leak |",
            "| --- | --- |",
        ]
        for _, row in low.iterrows():
            lines.append(f"| `{row['feature_name']}` | {row['reason']} |")
        lines.append("")

    lines += [
        "## 4. Null profile",
        "",
        "A null here means the aggregate is undefined for that applicant (e.g. a ratio whose "
        "denominator was zero, or a windowed statistic with no rows in the window) - not that "
        "the value is zero. Features with a high null share are reported so the pipeline's "
        "imputation choice is made with evidence rather than by default.",
        "",
        "| Block | Feature | Null share |",
        "| --- | --- | ---: |",
    ]
    high_null: list[tuple[str, str, float]] = []
    for name, entry in record["blocks"].items():
        for feature, share in entry["null_shares"].items():
            if share > 0.01:
                high_null.append((name, feature, share))
    for name, feature, share in sorted(high_null, key=lambda item: -item[2]):
        lines.append(f"| `{name}` | `{feature}` | {share:.1%} |")
    if not high_null:
        lines.append("| — | no feature exceeds a 1% null share | — |")

    lines += [
        "",
        "## 5. Generated SQL",
        "",
        "The aggregation SQL is rendered from the feature declarations, not hand-written, so "
        "it cannot drift from the matrix above. One block shown in full as an example; the "
        "rest are in `reports/data/silver_manifest.json`.",
        "",
        "```sql",
        record["blocks"]["bureau_balance"]["sql"],
        "```",
        "",
        "## 6. Provenance",
        "",
        "| Block | Parquet SHA-256 |",
        "| --- | --- |",
    ]
    for name, entry in record["blocks"].items():
        lines.append(f"| `{name}` | `{entry['parquet_sha256']}` |")
    lines += [
        "",
        "_Machine-readable version: `reports/data/silver_manifest.json`._",
        "",
    ]

    md_path = out_dir / "silver_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return matrix_path, json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="recompute every block")
    args = parser.parse_args()

    record = run(overwrite=args.overwrite)
    matrix_path, json_path, md_path = write_outputs(record)
    for path in (matrix_path, json_path, md_path):
        logger.info("wrote %s", path)
    logger.info("SILVER STATUS: %s", record["status"])
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
