"""Phases 25/26 - run the monitoring framework and the drift simulation.

Establishes the training split as the reference distribution, measures the test
split against it (genuine held-out evaluation), then injects five deliberate
perturbations and shows that the monitoring detects each one.

    python scripts/monitoring.py

Outputs:
    reports/monitoring/monitoring.json
    reports/monitoring/drift_simulation.csv
    reports/monitoring/monitoring_report.md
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

import joblib
import numpy as np
import pandas as pd

from credit_risk.config.paths import PATHS
from credit_risk.config.settings import load_experiment_config
from credit_risk.features.gold import gold_path
from credit_risk.models.metrics import evaluate_scores
from credit_risk.monitoring.drift import (
    PERTURBATIONS,
    SIMULATION_LABEL,
    categorical_drift,
    data_quality,
    feature_drift,
    score_drift,
)
from credit_risk.pipelines.splits import load_splits, split_frames
from credit_risk.utils.logging import get_logger
from credit_risk.utils.seed import set_global_seed

logger = get_logger(__name__)

WATCHED_CATEGORICAL = [
    "CODE_GENDER",
    "NAME_CONTRACT_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_INCOME_TYPE",
    "OCCUPATION_TYPE",
]

WATCHED = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "EXT_SOURCE_MEAN",
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "AGE_YEARS",
    "EMPLOYED_YEARS",
    "BUREAU_COUNT",
    "INST_LATE_RATIO",
    "CC_UTILISATION_MEAN",
]


def run() -> dict[str, Any]:
    started = time.time()
    config = load_experiment_config()
    set_global_seed(config.random_seed)
    rng = np.random.default_rng(config.random_seed)

    calibration = json.loads(
        (PATHS.reports / "calibration" / "calibration.json").read_text(encoding="utf-8")
    )
    model = joblib.load(PATHS.root / calibration["artifact"]["path"])

    gold = pd.read_parquet(gold_path())
    frames = split_frames(gold, load_splits())
    X_reference, _ = frames["train"]
    X_current, y_current = frames["test"]

    reference_scores = model.predict_risk(X_reference)
    current_scores = model.predict_risk(X_current)

    baseline_drift = feature_drift(X_reference, X_current, WATCHED)
    baseline_categorical = categorical_drift(
        X_reference, X_current, WATCHED_CATEGORICAL
    )
    baseline_score = score_drift(reference_scores, current_scores)
    baseline_quality = data_quality(X_reference, X_current)
    performance = evaluate_scores(y_current, current_scores, dataset="test").to_dict()
    logger.info(
        "held-out reference check: max feature PSI=%.4f, score PSI=%.4f (%s)",
        baseline_drift["psi"].max(),
        baseline_score["psi"],
        baseline_score["verdict"],
    )

    simulations: list[dict[str, Any]] = []
    for perturbation in PERTURBATIONS:
        perturbed = perturbation.apply(X_current, rng)
        scores = model.predict_risk(perturbed)
        drift = feature_drift(X_reference, perturbed, WATCHED)
        categorical = categorical_drift(X_reference, perturbed, WATCHED_CATEGORICAL)
        drift_score = score_drift(reference_scores, scores)
        quality = data_quality(X_reference, perturbed)
        worst = drift.iloc[0]
        worst_categorical = categorical.iloc[0] if len(categorical) else None
        max_missing = max(
            (abs(e["null_share_delta"]) for e in quality["largest_missingness_changes"]),
            default=0.0,
        )
        categorical_max = float(categorical['psi'].max()) if len(categorical) else 0.0
        detected = bool(
            drift["psi"].max() > 0.10
            or categorical_max > 0.10
            or abs(drift_score["mean_shift"]) > 0.002
            or max_missing > 0.05
        )
        simulations.append(
            {
                "name": perturbation.name,
                "description": perturbation.description,
                "expectation": perturbation.expectation,
                "max_feature_psi": float(drift["psi"].max()),
                "max_categorical_psi": categorical_max,
                "worst_categorical": (
                    str(worst_categorical["feature"])
                    if worst_categorical is not None
                    else None
                ),
                "worst_feature": str(worst["feature"]),
                "worst_feature_verdict": str(worst["verdict"]),
                "score_psi": drift_score["psi"],
                "score_verdict": drift_score["verdict"],
                "score_mean_shift": drift_score["mean_shift"],
                "max_missingness_delta": float(max_missing),
                "detected": detected,
                "label": SIMULATION_LABEL,
            }
        )
        logger.info(
            "  %-28s worst=%s PSI=%.4f score PSI=%.4f -> %s",
            perturbation.name,
            worst["feature"],
            drift["psi"].max(),
            drift_score["psi"],
            "DETECTED" if detected else "MISSED",
        )

    all_detected = all(entry["detected"] for entry in simulations)
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - started, 1),
        "model": calibration["model"],
        "reference": "train split",
        "current": "test split (genuine held-out data)",
        "held_out_evaluation": {
            "feature_drift": baseline_drift.to_dict(orient="records"),
            "categorical_drift": baseline_categorical.to_dict(orient="records"),
            "score_drift": baseline_score,
            "data_quality": baseline_quality,
            "performance": performance,
        },
        "drift_simulations": simulations,
        "all_perturbations_detected": all_detected,
        "label": SIMULATION_LABEL,
        "status": "PASS" if all_detected else "REVIEW",
    }


def write_outputs(record: dict[str, Any]) -> list[Path]:
    out_dir = PATHS.reports / "monitoring"
    PATHS.ensure(out_dir)
    written: list[Path] = []

    json_path = out_dir / "monitoring.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    written.append(json_path)

    simulations = pd.DataFrame(record["drift_simulations"])
    csv_path = out_dir / "drift_simulation.csv"
    simulations.to_csv(csv_path, index=False)
    written.append(csv_path)

    held_out = record["held_out_evaluation"]
    drift = pd.DataFrame(held_out["feature_drift"])
    performance = held_out["performance"]

    lines = [
        "# Monitoring",
        "",
        f"Generated: `{record['generated_at']}` | model: `{record['model']}` | "
        f"runtime: {record['runtime_seconds']}s | status: **{record['status']}**",
        "",
        "Regenerate with `python scripts/monitoring.py` (or `make monitor`).",
        "",
        "## 1. Two different things, kept separate",
        "",
        "| | What it is | Status here |",
        "| --- | --- | --- |",
        "| **Held-out evaluation** | the model measured on real data it never saw | genuine |",
        "| **Operational monitoring** | drift measured on live production traffic | "
        "**does not exist** - this platform has no production traffic |",
        "",
        "Section 2 is the first. Section 3 is a *simulation* of the second, built from "
        "deliberate perturbations, and every row of it is labelled as such. No number in "
        "this project represents observed production drift, because none was observed.",
        "",
        "## 2. Held-out evaluation (train as reference, test as current)",
        "",
        f"- Score PSI: **{held_out['score_drift']['psi']:.4f}** "
        f"({held_out['score_drift']['verdict']}) - as expected, the test split is drawn from "
        "the same population as train, so a stable reading here is a sanity check on the "
        "statistic itself rather than news.",
        f"- Test ROC-AUC **{performance['roc_auc']:.6f}**, Brier "
        f"**{performance['brier']:.6f}**, calibration bias "
        f"**{performance['calibration_bias']:+.6f}**.",
        f"- Schema intact: **{held_out['data_quality']['schema_intact']}**.",
        "",
        "| Feature | PSI | Verdict | Reference mean | Current mean |",
        "| --- | ---: | :---: | ---: | ---: |",
    ]
    for _, row in drift.head(8).iterrows():
        lines.append(
            f"| `{row['feature']}` | {row['psi']:.4f} | {row['verdict']} | "
            f"{row['reference_mean']:.4f} | {row['current_mean']:.4f} |"
        )

    lines += [
        "",
        "PSI bins are fixed on the **reference** quantiles. Recomputing bins per period "
        "would let them move with the drift and hide exactly what they exist to catch.",
        "",
        "## 3. Drift simulation",
        "",
        f"> **{SIMULATION_LABEL}**",
        "",
        "Five deliberate perturbations are injected into the held-out split. The point is "
        "not that drift occurred - it did not - but that the monitoring *would* catch it if "
        "it did.",
        "",
        "| Perturbation | What it simulates | Worst numeric | Numeric PSI | "
        "Categorical PSI | Detected |",
        "| --- | --- | --- | ---: | ---: | :---: |",
    ]
    for entry in record["drift_simulations"]:
        lines.append(
            f"| `{entry['name']}` | {entry['description']} | `{entry['worst_feature']}` | "
            f"{entry['max_feature_psi']:.4f} | {entry['max_categorical_psi']:.4f} | "
            f"{'yes' if entry['detected'] else '**NO**'} |"
        )

    lines += [
        "",
        f"All perturbations detected: **{record['all_perturbations_detected']}**.",
        "",
        "### What each was expected to trip",
        "",
    ]
    for entry in record["drift_simulations"]:
        lines.append(f"- `{entry['name']}`: {entry['expectation']}")

    lines += [
        "",
        "## 4. What is not monitored, and why",
        "",
        "- **Performance drift** needs labels, and labels arrive months after the decision. "
        "In production that delay is the fundamental problem of credit-risk monitoring; here "
        "there is no production at all.",
        "- **Service health** (request volume, latency, error rate) belongs to a running "
        "deployment. The API exposes `/health` and `/ready`; no real traffic has ever hit "
        "them.",
        "- **Fairness drift** is computed in the fairness phase on held-out data; tracking it "
        "over time would require time, which this dataset does not have.",
        "",
    ]
    md_path = out_dir / "monitoring_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    written.append(md_path)
    return written


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    record = run()
    for path in write_outputs(record):
        logger.info("wrote %s", path)
    logger.info("MONITORING STATUS: %s", record["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
