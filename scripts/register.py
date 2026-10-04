"""Phases 18 + 23 - initialise the database, track runs in MLflow, register the champion.

Reads the evidence files produced by the pipeline and turns them into:

- an MLflow run per trained candidate (including the ones that lost);
- a row in ``model_versions`` per candidate, with exactly one champion;
- the active policy version;
- a recorded validation run and monitoring snapshot.

    python scripts/register.py
    python scripts/register.py --reset      # drop and recreate the schema

Outputs:
    artifacts/platform.db (or $DATABASE_URL)
    mlruns/
    reports/registry/registry.json
    reports/registry/registry_report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_root / "src"))
    sys.path.insert(0, str(_root))  # `database` and `api` live at the repo root

from database.repository import (
    init_database,
    promote_model,
    record_monitoring,
    record_system_event,
    record_validation_run,
    register_model,
    register_policy,
    session_scope,
)

from credit_risk.config.paths import PATHS
from credit_risk.governance.registry import EXPERIMENT, list_runs, log_run, registry_state
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)


def read(relative: str) -> dict[str, Any]:
    path = PATHS.root / relative
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def track_runs(benchmark: dict[str, Any], calibration: dict[str, Any]) -> list[str]:
    """One MLflow run per candidate, plus one for the calibration decision."""
    tracked: list[str] = []
    champion = benchmark.get("selection", {}).get("champion")
    for model in benchmark.get("models", []):
        test = model["reports"]["test"]
        validation = model["reports"]["validation"]
        record = log_run(
            name=model["name"],
            params={**model["params"], "pipeline_kind": model["pipeline_kind"]},
            metrics={
                "validation_roc_auc": validation["roc_auc"],
                "validation_pr_auc": validation["pr_auc"],
                "test_roc_auc": test["roc_auc"],
                "test_pr_auc": test["pr_auc"],
                "test_brier": test["brier"],
                "test_ks": test["ks"],
                "calibration_bias": test["calibration_bias"],
                "overfitting_gap": model["overfitting_gap"],
                "fit_seconds": model["fit_seconds"],
                "artifact_mb": model["artifact_bytes"] / 1024**2,
            },
            tags={
                "family": model["family"],
                "champion": str(model["name"] == champion),
                "n_features": str(model["layout"]["n_total"]),
            },
        )
        if record:
            tracked.append(record.run_id)
            logger.info("  tracked %-20s run %s", model["name"], record.run_id[:8])

    if calibration:
        method = calibration["selection"]["method"]
        record = log_run(
            name=f"calibration-{method}",
            params={"selected_method": method, "rule": calibration["selection"]["rule"]},
            metrics={
                f"test_{key}": calibration["test"][method][key]
                for key in ("log_loss", "brier", "calibration_bias", "roc_auc")
            },
            tags={"phase": "calibration"},
        )
        if record:
            tracked.append(record.run_id)
    return tracked


def run(reset: bool) -> dict[str, Any]:
    benchmark = read("reports/models/benchmark.json")
    calibration = read("reports/calibration/calibration.json")
    threshold = read("reports/decisioning/threshold_lab.json")
    validation = read("validation_reports/validation.json")
    monitoring = read("reports/monitoring/monitoring.json")
    gold = read("reports/data/gold_manifest.json")

    if not benchmark or not calibration:
        raise FileNotFoundError("run `make pipeline` before registering")

    init_database(drop=reset)
    logger.info("tracking %s runs in MLflow", len(benchmark.get("models", [])))
    tracked = track_runs(benchmark, calibration)

    champion_name = benchmark["selection"]["champion"]
    registered: list[dict[str, Any]] = []

    with session_scope() as session:
        record_system_event(
            session,
            kind="registry_sync",
            message="registering models and policy from evidence files",
            experiment=EXPERIMENT,
        )

        champion_id: str | None = None
        for model in benchmark["models"]:
            test = model["reports"]["test"]
            is_champion = model["name"] == champion_name
            record = register_model(
                session,
                name=model["name"],
                version=model["artifact_sha256"][:12],
                stage="candidate",
                artifact_path=f"artifacts/models/{model['name']}.joblib",
                artifact_sha256=model["artifact_sha256"],
                calibration_method=(
                    calibration["selection"]["method"] if is_champion else None
                ),
                test_roc_auc=test["roc_auc"],
                test_brier=test["brier"],
                calibration_bias=test["calibration_bias"],
                feature_schema_version="gold-v1",
                training_rows=gold.get("modelling", {}).get("rows"),
                notes=model["rationale"],
            )
            if is_champion:
                champion_id = record.id
            registered.append(
                {"name": record.name, "version": record.version, "stage": record.stage}
            )

        # Challengers are challengers, not candidates: the ones that were
        # statistically tied with the leader are the real fallback options.
        tied = set(benchmark["selection"].get("statistically_tied", []))
        for entry in registered:
            if entry["name"] in tied and entry["name"] != champion_name:
                entry["stage"] = "challenger"

        from database.models import ModelVersion
        from sqlalchemy import select

        for record in session.scalars(select(ModelVersion)):
            if record.name in tied and record.name != champion_name:
                record.stage = "challenger"

        if champion_id:
            promote_model(session, champion_id, "champion")
            logger.info("promoted %s to champion", champion_name)

        if threshold:
            policy = threshold["policy"]
            register_policy(
                session,
                version=policy["version"],
                review_threshold=policy["review_threshold"],
                decline_threshold=policy["decline_threshold"],
                bands=policy["bands"],
                cost_matrix=threshold["costs"],
                active=True,
                notes=policy["notes"],
            )
            logger.info("registered policy %s", policy["version"])

        if validation:
            record_validation_run(session, validation)
        if monitoring:
            held_out = monitoring["held_out_evaluation"]
            record_monitoring(
                session,
                {
                    "reference": monitoring["reference"],
                    "current": monitoring["current"],
                    "max_feature_psi": max(
                        (row["psi"] for row in held_out["feature_drift"]), default=None
                    ),
                    "score_psi": held_out["score_drift"]["psi"],
                    "schema_intact": held_out["data_quality"]["schema_intact"],
                    "simulated": True,
                    "detail": {"label": monitoring["label"]},
                },
            )

    state = registry_state()
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "experiment": EXPERIMENT,
        "mlflow_runs_tracked": len(tracked),
        "mlflow_runs_total": len(list_runs()),
        "registered": registered,
        "state": state,
        "status": "PASS" if state.get("champion") else "FAIL",
    }


def write_outputs(record: dict[str, Any]) -> list[Path]:
    out_dir = PATHS.reports / "registry"
    PATHS.ensure(out_dir)
    json_path = out_dir / "registry.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    state = record["state"]
    champion = state.get("champion") or {}
    policy = state.get("policy") or {}

    lines = [
        "# Model Registry",
        "",
        f"Generated: `{record['generated_at']}` | status: **{record['status']}**",
        "",
        "Regenerate with `python scripts/register.py` (or `make register`).",
        "",
        "## 1. Two registries, two questions",
        "",
        "| | Question it answers | Where |",
        "| --- | --- | --- |",
        "| MLflow | *What did we try?* Every run, including the losers. | `mlruns/` |",
        "| Operational DB | *What is serving right now?* | `model_versions` table |",
        "",
        "The serving path reads the second. V0's scorer loaded `best_model.joblib` by "
        "filename, which answers neither question and silently changes meaning whenever "
        "someone retrains.",
        "",
        f"MLflow experiment `{record['experiment']}`: **{record['mlflow_runs_total']}** runs "
        f"tracked ({record['mlflow_runs_tracked']} in this sync).",
        "",
        "## 2. Registered versions",
        "",
        "| Model | Version | Stage | Test ROC-AUC |",
        "| --- | --- | :---: | ---: |",
    ]
    for version in state.get("versions", []):
        auc = version.get("test_roc_auc")
        lines.append(
            f"| `{version['name']}` | `{version['version']}` | **{version['stage']}** | "
            f"{auc:.6f} |"
            if auc
            else f"| `{version['name']}` | `{version['version']}` | **{version['stage']}** | n/a |"
        )

    lines += [
        "",
        "Stages are `candidate → challenger → champion → retired`. Promotion to champion "
        "retires the incumbent in the same transaction: **exactly one champion at a time** "
        "is an invariant, not a convention, because two champions means the serving path is "
        "ambiguous.",
        "",
        "## 3. Active serving configuration",
        "",
    ]
    if champion:
        lines += [
            "| Field | Value |",
            "| --- | --- |",
            f"| Champion | `{champion['name']}` |",
            f"| Version | `{champion['version']}` |",
            f"| Artefact | `{champion['artifact_path']}` |",
            f"| Calibration | `{champion.get('calibration_method')}` |",
            f"| Test ROC-AUC | {champion.get('test_roc_auc', float('nan')):.6f} |",
            f"| Policy | `{policy.get('version')}` |",
            f"| Review / decline | {policy.get('review_threshold', 0):.4f} / "
            f"{policy.get('decline_threshold', 0):.4f} |",
            "",
            "A prediction is traceable to this exact pair: the audit trail stores both "
            "foreign keys, so a decision can be re-derived years later from the model and "
            "policy that produced it - not from whatever is on disk at the time of asking.",
        ]
    else:
        lines.append("_No champion registered._")

    lines += [
        "",
        "## 4. Lineage",
        "",
        "```",
        "raw data (SHA-256 per table)",
        "  -> feature store (manifest per zone)",
        "    -> split assignment (SHA-256)",
        "      -> training run (MLflow run_id)",
        "        -> model version (SHA-256, registry row)",
        "          -> calibration method",
        "            -> policy version",
        "              -> prediction event (both FKs + payload digest)",
        "```",
        "",
        "Every arrow is a recorded identifier, so the chain is followable in either "
        "direction.",
        "",
    ]
    md_path = out_dir / "registry_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return [json_path, md_path]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="drop and recreate the schema")
    args = parser.parse_args()

    record = run(args.reset)
    for path in write_outputs(record):
        logger.info("wrote %s", path)
    logger.info("REGISTRY STATUS: %s", record["status"])
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
