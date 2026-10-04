"""Phase 3 - run the data contracts against the gold tables.

    python scripts/validate_data.py

Outputs:
    reports/validation/data_validation.json
    reports/validation/data_validation.md

Exit code is non-zero when any contract statement fails, so this is usable as a
CI gate and as a pipeline precondition.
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

from credit_risk.config.paths import PATHS
from credit_risk.data.bronze import connect, quote_path
from credit_risk.features.gold import gold_path
from credit_risk.utils.logging import get_logger
from credit_risk.validation.contracts import CONTRACTS
from credit_risk.validation.runner import failures, run_contract, summarise

logger = get_logger(__name__)


def run() -> dict[str, Any]:
    started = time.time()
    con = connect()
    tables: dict[str, Any] = {}

    for name, contract in CONTRACTS.items():
        path = gold_path(name)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found - run `python scripts/build_gold.py` first"
            )
        relation = f"read_parquet('{quote_path(path)}')"
        results = run_contract(con, relation, contract)
        counts = summarise(results)
        tables[name] = {
            "contract": contract.name,
            "notes": contract.notes,
            "counts": counts,
            "results": [result.to_dict() for result in results],
            "failures": [result.to_dict() for result in failures(results)],
            "status": "PASS" if counts["FAIL"] == 0 else "FAIL",
        }
        logger.info(
            "%-22s %s checks: %s pass, %s fail, %s skip -> %s",
            name,
            len(results),
            counts["PASS"],
            counts["FAIL"],
            counts["SKIP"],
            tables[name]["status"],
        )
        for failure in failures(results):
            logger.warning(
                "  FAIL %s.%s %s: observed=%s expected=%s",
                failure.table,
                failure.column,
                failure.check,
                failure.observed,
                failure.expected,
            )

    total = {
        key: sum(entry["counts"].get(key, 0) for entry in tables.values())
        for key in ("PASS", "FAIL", "SKIP")
    }
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - started, 1),
        "tables": tables,
        "totals": total,
        "status": "PASS" if total["FAIL"] == 0 else "FAIL",
    }


def write_outputs(record: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = PATHS.reports / "validation"
    PATHS.ensure(out_dir)
    json_path = out_dir / "data_validation.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    totals = record["totals"]
    lines: list[str] = [
        "# Data Validation - Contract Results",
        "",
        f"Generated: `{record['generated_at']}` | runtime: {record['runtime_seconds']}s",
        f"Global status: **{record['status']}** "
        f"({totals['PASS']} pass, {totals['FAIL']} fail, {totals['SKIP']} skip)",
        "",
        "Regenerate with `python scripts/validate_data.py` (or `make validate`). "
        "The script exits non-zero on any failure, so it works as a CI gate.",
        "",
        "## 1. Why contracts rather than diagnostics",
        "",
        "V0 printed missing-value tables and range summaries into notebook output and moved "
        "on; nothing could fail. Here every statement about the data is an executable "
        "predicate with a PASS/FAIL and the count of offending rows. The same contract "
        "objects drive this report and `tests/unit/test_contracts.py`.",
        "",
        "## 2. Results by table",
        "",
        "| Table | Checks | Pass | Fail | Skip | Status |",
        "| --- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for name, entry in record["tables"].items():
        counts = entry["counts"]
        lines.append(
            f"| `{name}` | {len(entry['results'])} | {counts['PASS']} | {counts['FAIL']} | "
            f"{counts['SKIP']} | **{entry['status']}** |"
        )

    any_failures = any(entry["failures"] for entry in record["tables"].values())
    lines += ["", "## 3. Failures", ""]
    if any_failures:
        lines += [
            "| Table | Column | Check | Observed | Expected |",
            "| --- | --- | --- | --- | --- |",
        ]
        for entry in record["tables"].values():
            for failure in entry["failures"]:
                lines.append(
                    f"| {failure['table']} | `{failure['column']}` | {failure['check']} | "
                    f"{failure['observed']} | {failure['expected']} |"
                )
    else:
        lines.append("None. Every declared invariant holds on the current gold tables.")

    lines += [
        "",
        "## 4. What is actually checked",
        "",
        "| Check | Meaning |",
        "| --- | --- |",
        "| `row_count` / `column_count` | the table has the expected shape |",
        "| `primary_key_unique` | one row per applicant, no silent join fan-out |",
        "| `forbidden_column_absent` | the label and every availability-dropped feature "
        "stay out of the feature matrix |",
        "| `finite` | no ratio produced ±inf, i.e. every denominator is guarded |",
        "| `not_null` / `max_null_share` | required fields are populated within a stated budget |",
        "| `minimum` / `maximum` | values stay inside their physically possible range |",
        "| `allowed_values` | categorical columns contain no unseen category |",
        "| `unique` | identifier columns are identifiers |",
        "",
        "## 5. Notable invariants",
        "",
        "- `DAYS_BIRTH`, `DAYS_REGISTRATION`, `DAYS_ID_PUBLISH` must never be positive: a "
        "positive relative offset would mean the field was recorded after the application.",
        "- `PREV_DAYS_DECISION_MAX <= -1`: every previous decision strictly predates the "
        "current application.",
        "- `AGE_YEARS` between 18 and 100, `EMPLOYED_YEARS` at most 100 - the check that would "
        "have caught V0 treating the `DAYS_EMPLOYED` sentinel as a 1,000-year employment.",
        "- `EXT_SOURCE_*` bounded to [0, 1]; `EXT_SOURCE_COUNT` to [0, 3].",
        "- All six `HAS_*_HISTORY` indicators are strictly binary and never null.",
        "",
        "_Machine-readable version: `reports/validation/data_validation.json`._",
        "",
    ]

    md_path = out_dir / "data_validation.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    record = run()
    for path in write_outputs(record):
        logger.info("wrote %s", path)
    logger.info("VALIDATION STATUS: %s", record["status"])
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
