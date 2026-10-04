"""Phase 5 - materialise the canonical train/validation/test assignment.

    python scripts/build_splits.py

Outputs:
    data/gold/splits.parquet
    reports/validation/splits.json
    reports/validation/splits.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from credit_risk.config.paths import PATHS
from credit_risk.config.settings import load_experiment_config
from credit_risk.features.gold import gold_path
from credit_risk.pipelines.splits import build_splits, describe
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)


def run() -> dict[str, Any]:
    config = load_experiment_config()
    path = gold_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python scripts/build_gold.py` first")

    gold = pd.read_parquet(path, columns=["SK_ID_CURR", config.target])
    assignment = build_splits(gold, config)
    summary = describe(assignment, gold.set_index("SK_ID_CURR")[config.target])
    logger.info("sizes: %s", summary["sizes"])
    logger.info("event rates: %s", summary["event_rates"])

    base_rate = float(gold[config.target].mean())
    checks = [
        {
            "check": "every_applicant_assigned_once",
            "status": "PASS" if summary["total"] == len(gold) else "FAIL",
            "detail": f"{summary['total']} of {len(gold)}",
        },
        {
            "check": "shares_match_the_protocol",
            "status": "PASS"
            if abs(summary["shares"]["train"] - config.split.train) < 0.001
            else "FAIL",
            "detail": summary["shares"],
        },
        {
            "check": "stratification_preserves_the_event_rate",
            "status": "PASS"
            if all(abs(rate - base_rate) < 0.002 for rate in summary["event_rates"].values())
            else "FAIL",
            "detail": {"base_rate": base_rate, **summary["event_rates"]},
        },
    ]
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": {
            "random_seed": config.random_seed,
            "train": config.split.train,
            "validation": config.split.validation,
            "test": config.split.test,
            "stratified_on": config.target,
        },
        "summary": summary,
        "checks": checks,
        "status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL",
    }


def write_outputs(record: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = PATHS.reports / "validation"
    PATHS.ensure(out_dir)
    json_path = out_dir / "splits.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    summary = record["summary"]
    protocol = record["protocol"]
    lines = [
        "# Canonical Split - Experimental Protocol",
        "",
        f"Generated: `{record['generated_at']}` | status: **{record['status']}**",
        "",
        "Regenerate with `python scripts/build_splits.py` (or `make splits`).",
        "",
        "## 1. Protocol",
        "",
        "| Setting | Value |",
        "| --- | --- |",
        f"| random seed | `{protocol['random_seed']}` |",
        f"| stratified on | `{protocol['stratified_on']}` |",
        f"| train / validation / test | {protocol['train']:.0%} / "
        f"{protocol['validation']:.0%} / {protocol['test']:.0%} |",
        f"| out-of-time split | **{summary['temporal_split']}** |",
        "",
        "The split is stored as an assignment table (`SK_ID_CURR` -> label), not as three "
        "copies of the feature matrix, so train and test are always views over one gold "
        "table and cannot drift apart in content.",
        "",
        "## 2. Result",
        "",
        "| Split | Rows | Share | Event rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, size in summary["sizes"].items():
        lines.append(
            f"| {name} | {size:,} | {summary['shares'][name]:.1%} | "
            f"{summary['event_rates'][name]:.6f} |"
        )
    lines += [
        f"| **total** | **{summary['total']:,}** | 100.0% | |",
        "",
        f"Split artefact SHA-256: `{summary['sha256']}`",
        "",
        "## 3. Checks",
        "",
        "| Check | Result | Detail |",
        "| --- | :---: | --- |",
    ]
    for check in record["checks"]:
        lines.append(f"| {check['check']} | **{check['status']}** | {check['detail']} |")
    lines += [
        "",
        "## 4. Rules that follow",
        "",
        "- Preprocessing statistics are fitted on **train only**.",
        "- Hyperparameter search and calibration use **train and validation only**.",
        "- The **test** split is scored once, after model selection is frozen.",
        "- No out-of-time evaluation is reported, because the public Home Credit release "
        "carries no absolute application date (ADR-005). Inventing one would be fabrication.",
        "",
    ]
    md_path = out_dir / "splits.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    record = run()
    for path in write_outputs(record):
        logger.info("wrote %s", path)
    logger.info("SPLIT STATUS: %s", record["status"])
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
