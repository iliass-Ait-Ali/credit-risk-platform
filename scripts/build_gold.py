"""Phase 2.4 - build the model-ready gold applicant table.

Joins the application table to every silver history block with explicit
``HAS_<BLOCK>_HISTORY`` indicators, adds the application-level derived features,
and refreshes the feature availability matrix so it covers application features
as well as history aggregates.

    python scripts/build_gold.py               # build if missing + profile
    python scripts/build_gold.py --overwrite   # rebuild

Outputs:
    data/gold/application_features.parquet
    data/gold/application_scoring.parquet   (unlabelled application_test)
    reports/feature_availability_matrix.csv
    reports/data/gold_manifest.json
    reports/data/gold_report.md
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
import pandas as pd
import psutil

from credit_risk.config.paths import PATHS
from credit_risk.data.bronze import connect
from credit_risk.features.application import APPLICATION_FEATURES
from credit_risk.features.gold import build_gold, build_gold_sql
from credit_risk.features.silver import availability_matrix
from credit_risk.features.specs import SILVER_BLOCKS
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

MEMORY_LIMIT = "4GB"


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1024**2


def full_availability_matrix() -> pd.DataFrame:
    """History aggregates plus the application-level derived features."""
    history = availability_matrix()
    application = pd.DataFrame(
        [
            {
                "feature_name": feature.name,
                "source_table": "application_train",
                "definition": feature.definition,
                "aggregation": feature.aggregation,
                "availability_time": feature.availability,
                "potential_leakage": feature.leakage_risk,
                "decision": feature.decision,
                "reason": feature.reason,
            }
            for feature in APPLICATION_FEATURES
        ]
    )
    return pd.concat([application, history], ignore_index=True)


def run(overwrite: bool = False) -> dict[str, Any]:
    started = time.time()
    con = connect(memory_limit=MEMORY_LIMIT)
    peak_rss = _rss_mb()

    logger.info("gold: application_features (labelled modelling table)")
    modelling = build_gold(con, source="application_train", overwrite=overwrite)
    peak_rss = max(peak_rss, _rss_mb())
    logger.info(
        "  rows=%s columns=%s (application=%s derived=%s history=%s indicators=%s) %.1fs",
        f"{modelling.rows:,}",
        modelling.columns,
        modelling.application_columns,
        modelling.derived_columns,
        modelling.history_columns,
        modelling.indicator_columns,
        modelling.seconds,
    )

    logger.info("gold: application_scoring (unlabelled, proves the path is reusable)")
    scoring = build_gold(
        con,
        source="application_test",
        name="application_scoring",
        overwrite=overwrite,
    )
    peak_rss = max(peak_rss, _rss_mb())
    logger.info("  rows=%s columns=%s", f"{scoring.rows:,}", scoring.columns)

    matrix = full_availability_matrix()
    checks = [
        {
            "check": "target_present_in_modelling_table",
            "status": "PASS" if "TARGET" in modelling.null_shares else "FAIL",
        },
        {
            "check": "target_absent_from_scoring_table",
            "status": "PASS" if "TARGET" not in scoring.null_shares else "FAIL",
        },
        {
            "check": "one_row_per_applicant",
            "status": "PASS" if modelling.rows == 307_511 else "FAIL",
            "detail": modelling.rows,
        },
        {
            "check": "schema_parity_between_modelling_and_scoring",
            "status": "PASS" if modelling.columns == scoring.columns + 1 else "FAIL",
            "detail": f"{modelling.columns} vs {scoring.columns} (+TARGET)",
        },
        {
            "check": "every_history_block_has_an_indicator",
            "status": "PASS"
            if modelling.indicator_columns == len(SILVER_BLOCKS)
            else "FAIL",
        },
        {
            "check": "no_dropped_feature_reached_gold",
            "status": "PASS"
            if not (
                {row["feature_name"] for _, row in matrix.iterrows() if row["decision"] == "DROP"}
                & set(modelling.null_shares)
            )
            else "FAIL",
        },
    ]

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - started, 1),
        "duckdb_version": duckdb.__version__,
        "peak_rss_during_build_mb": round(peak_rss, 1),
        "modelling": modelling.to_dict(),
        "scoring": scoring.to_dict(),
        "sql": build_gold_sql(),
        "availability_summary": {
            "declared": int(len(matrix)),
            "kept": int((matrix["decision"] == "KEEP").sum()),
            "dropped": int((matrix["decision"] == "DROP").sum()),
            "application_features": len(APPLICATION_FEATURES),
        },
        "checks": checks,
        "status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL",
    }


def write_outputs(record: dict[str, Any]) -> tuple[Path, Path, Path]:
    out_dir = PATHS.reports / "data"
    PATHS.ensure(out_dir)

    matrix = full_availability_matrix()
    matrix_path = PATHS.reports / "feature_availability_matrix.csv"
    matrix.to_csv(matrix_path, index=False, encoding="utf-8")

    json_path = out_dir / "gold_manifest.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    modelling = record["modelling"]
    scoring = record["scoring"]
    summary = record["availability_summary"]

    lines: list[str] = [
        "# Gold Zone - Model-Ready Applicant Table",
        "",
        f"Generated: `{record['generated_at']}` | runtime: {record['runtime_seconds']}s | "
        f"peak RSS {record['peak_rss_during_build_mb']:,.0f} MB",
        f"Global status: **{record['status']}**",
        "",
        "Regenerate with `python scripts/build_gold.py` (or `make gold`).",
        "",
        "## 1. Shape",
        "",
        "| | Modelling (`application_train`) | Scoring (`application_test`) |",
        "| --- | ---: | ---: |",
        f"| Rows | {modelling['rows']:,} | {scoring['rows']:,} |",
        f"| Columns | {modelling['columns']} | {scoring['columns']} |",
        f"| Event rate | {modelling['event_rate']:.6f} | n/a (unlabelled) |",
        f"| Parquet | {modelling['parquet_bytes'] / 1024**2:,.1f} MB | "
        f"{scoring['parquet_bytes'] / 1024**2:,.1f} MB |",
        "",
        "Column budget for the modelling table:",
        "",
        "| Group | Columns |",
        "| --- | ---: |",
        f"| raw application columns (incl. `SK_ID_CURR`, `TARGET`) | "
        f"{modelling['application_columns']} |",
        f"| application-level derived features | {modelling['derived_columns']} |",
        f"| history aggregates from silver | {modelling['history_columns']} |",
        f"| `HAS_*_HISTORY` indicators | {modelling['indicator_columns']} |",
        f"| **total** | **{modelling['columns']}** |",
        "",
        "The scoring table is built by the same code path from `application_test` and carries "
        "the identical schema minus `TARGET`. That is the check V0 could not perform at all: "
        "it had no reusable path from a raw applicant to a feature vector.",
        "",
        "## 2. History coverage as modelled",
        "",
        "Each `HAS_*_HISTORY` flag is 1 when the applicant actually appears in that silver "
        "block. Absence stays NULL in the value columns; the flag is what the model learns "
        "from (ADR-015).",
        "",
        "| Indicator | Share of applicants |",
        "| --- | ---: |",
    ]
    for name, share in modelling["history_coverage"].items():
        lines.append(f"| `{name}` | {share:.1%} |")

    lines += [
        "",
        "## 3. Availability matrix",
        "",
        f"Now covers application features as well as history aggregates: "
        f"**{summary['declared']} declared → {summary['kept']} kept, "
        f"{summary['dropped']} dropped** "
        f"({summary['application_features']} of them application-level). "
        "Full matrix: `reports/feature_availability_matrix.csv`.",
        "",
        "## 4. Structural checks",
        "",
        "| Check | Result |",
        "| --- | --- |",
    ]
    for check in record["checks"]:
        detail = f" ({check['detail']})" if "detail" in check else ""
        lines.append(f"| {check['check']} | **{check['status']}**{detail} |")

    lines += [
        "",
        "## 5. Highest null shares",
        "",
        "Nothing here is imputed: imputation is a fitted statistic and belongs in the "
        "pipeline (Phase 4), where it can be fitted on training data only. V0 imputed on the "
        "full table before splitting, which is the leakage this layering prevents.",
        "",
        "| Column | Null share |",
        "| --- | ---: |",
    ]
    top_nulls = sorted(modelling["null_shares"].items(), key=lambda kv: -kv[1])[:15]
    for column, share in top_nulls:
        lines.append(f"| `{column}` | {share:.1%} |")

    lines += [
        "",
        "## 6. Generated SQL",
        "",
        "```sql",
        record["sql"][:4000],
        "```",
        "",
        "## 7. Provenance",
        "",
        f"- `data/gold/application_features.parquet` — `{modelling['parquet_sha256']}`",
        f"- `data/gold/application_scoring.parquet` — `{scoring['parquet_sha256']}`",
        "",
        "_Machine-readable version: `reports/data/gold_manifest.json`._",
        "",
    ]

    md_path = out_dir / "gold_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return matrix_path, json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="rebuild the gold tables")
    args = parser.parse_args()

    record = run(overwrite=args.overwrite)
    for path in write_outputs(record):
        logger.info("wrote %s", path)
    logger.info("GOLD STATUS: %s", record["status"])
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
