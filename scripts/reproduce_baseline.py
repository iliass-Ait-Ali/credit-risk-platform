"""Phase 1 - reproduce and freeze the Legacy V0 baseline.

Recomputes every headline V0 metric from the frozen artefacts, scores all six
persisted V0 estimators on the identical hold-out split, records provenance
digests, and fails loudly when a recomputed value drifts from the value the V0
documentation claims.

    python scripts/reproduce_baseline.py            # full run (~2 min)
    python scripts/reproduce_baseline.py --quick    # champion only, no bootstrap

Outputs:
    reports/baseline/baseline_metrics.json
    reports/baseline/baseline_report.md
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

if __package__ in (None, ""):  # allow `python scripts/reproduce_baseline.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk.config.paths import PATHS
from credit_risk.config.settings import load_experiment_config
from credit_risk.data.legacy import LegacySplits, load_legacy_model, load_legacy_splits
from credit_risk.models.metrics import bootstrap_auc_ci, evaluate_scores, lift_table
from credit_risk.utils.logging import get_logger
from credit_risk.utils.seed import set_global_seed

logger = get_logger(__name__)

METRIC_ALIASES = {
    "test_roc_auc": "roc_auc",
    "test_pr_auc": "pr_auc",
    "test_accuracy": "accuracy",
    "test_precision": "precision",
    "test_recall": "recall",
    "test_f1": "f1",
}


def load_baseline_config(path: Path | None = None) -> dict[str, Any]:
    config_path = path or PATHS.configs / "baseline.yaml"
    with config_path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _score(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Return P(class == 1), tolerating estimators without ``predict_proba``."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, 1]
    raw = np.asarray(model.decision_function(X), dtype=float)
    return 1.0 / (1.0 + np.exp(-raw))


def check_shapes(splits: LegacySplits, expected: dict[str, int]) -> list[dict[str, Any]]:
    observed = {
        "train_rows": splits.sizes()["train"],
        "validation_rows": splits.sizes()["validation"],
        "test_rows": splits.sizes()["test"],
        "n_features": splits.X_train.shape[1],
    }
    return [
        {
            "check": name,
            "expected": expected[name],
            "observed": observed[name],
            "status": "PASS" if expected[name] == observed[name] else "FAIL",
        }
        for name in expected
    ]


def check_metrics(
    report_dict: dict[str, Any], expected: dict[str, float], tolerance: float
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for documented_name, metric in METRIC_ALIASES.items():
        if documented_name not in expected:
            continue
        target = float(expected[documented_name])
        observed = float(report_dict[metric])
        delta = observed - target
        checks.append(
            {
                "check": documented_name,
                "expected": target,
                "observed": observed,
                "delta": delta,
                "status": "PASS" if abs(delta) <= tolerance else "FAIL",
            }
        )
    return checks


def run(quick: bool = False) -> dict[str, Any]:
    started = time.time()
    experiment = load_experiment_config()
    baseline = load_baseline_config()
    set_global_seed(experiment.random_seed)

    logger.info("loading frozen V0 splits from %s", PATHS.legacy_processed)
    splits = load_legacy_splits()
    logger.info(
        "splits: train=%s validation=%s test=%s features=%s",
        *splits.sizes().values(),
        splits.X_train.shape[1],
    )

    threshold = float(baseline["decision_threshold"])
    champion_model, champion_provenance = load_legacy_model(baseline["model_file"])

    if champion_provenance["n_features_in"] not in (None, splits.X_train.shape[1]):
        raise ValueError(
            "champion expects "
            f"{champion_provenance['n_features_in']} features but the frozen split "
            f"has {splits.X_train.shape[1]}"
        )

    datasets = {
        "validation": (splits.X_val, splits.y_val),
        "test": (splits.X_test, splits.y_test),
    }

    champion_reports: dict[str, Any] = {}
    champion_scores: dict[str, np.ndarray] = {}
    for name, (X, y) in datasets.items():
        t0 = time.time()
        scores = _score(champion_model, X)
        elapsed = time.time() - t0
        champion_scores[name] = scores
        champion_reports[name] = evaluate_scores(
            y,
            scores,
            dataset=name,
            threshold=threshold,
            extras={
                "predict_seconds": round(elapsed, 3),
                "rows_per_second": round(len(X) / elapsed, 1) if elapsed else None,
            },
        ).to_dict()
        logger.info("champion %s ROC-AUC=%.16f", name, champion_reports[name]["roc_auc"])

    verification = {
        "shapes": check_shapes(splits, baseline["expected_shapes"]),
        "metrics": check_metrics(
            champion_reports["test"],
            baseline["expected_metrics"],
            float(baseline["tolerance"]),
        ),
    }

    challengers: dict[str, Any] = {}
    if not quick:
        for filename in baseline.get("challenger_models", []):
            model, provenance = load_legacy_model(filename)
            label = Path(filename).stem
            entry: dict[str, Any] = {"provenance": provenance}
            for name, (X, y) in datasets.items():
                entry[name] = evaluate_scores(
                    y, _score(model, X), dataset=name, threshold=threshold
                ).to_dict()
            challengers[label] = entry
            logger.info("challenger %-20s test ROC-AUC=%.6f", label, entry["test"]["roc_auc"])

    bootstrap: dict[str, Any] = {}
    if not quick:
        bootstrap = bootstrap_auc_ci(
            splits.y_test,
            champion_scores["test"],
            n_bootstrap=experiment.n_bootstrap,
            seed=experiment.random_seed,
        )
        logger.info(
            "champion test AUC 95%% CI [%.4f, %.4f]", bootstrap["ci_low"], bootstrap["ci_high"]
        )

    deciles = lift_table(splits.y_test, champion_scores["test"])

    record = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - started, 1),
        "mode": "quick" if quick else "full",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "experiment": {
            "random_seed": experiment.random_seed,
            "target": experiment.target,
            "primary_metric": experiment.primary_metric,
            "decision_threshold": threshold,
        },
        "data": {
            "sizes": splits.sizes(),
            "event_rates": splits.event_rates(),
            "n_features": splits.X_train.shape[1],
            "artifact_sha256": splits.digests,
        },
        "champion": {
            "label": baseline["model_label"],
            "provenance": champion_provenance,
            "reports": champion_reports,
            "bootstrap_test_auc": bootstrap,
            "test_deciles": deciles.to_dict(orient="records"),
        },
        "challengers": challengers,
        "verification": verification,
        "status": (
            "PASS"
            if all(
                check["status"] == "PASS"
                for group in verification.values()
                for check in group
            )
            else "FAIL"
        ),
    }
    return record


def _fmt(value: Any, digits: int = 6) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_outputs(record: dict[str, Any]) -> tuple[Path, Path]:
    PATHS.ensure(PATHS.baseline_reports)
    json_path = PATHS.baseline_reports / "baseline_metrics.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    test = record["champion"]["reports"]["test"]
    validation = record["champion"]["reports"]["validation"]
    lines: list[str] = [
        "# Legacy V0 Baseline - Reproduction Record",
        "",
        f"Generated: `{record['generated_at']}` | mode: `{record['mode']}` | "
        f"runtime: {record['runtime_seconds']}s",
        f"Global status: **{record['status']}**",
        "",
        "Regenerate with `python scripts/reproduce_baseline.py` "
        "(or `make reproduce-baseline`).",
        "",
        "## 1. What is being reproduced",
        "",
        "The V0 system is an offline notebook study. Its champion artefact "
        f"(`{record['champion']['provenance']['file']}`, "
        f"`{record['champion']['provenance']['class']}`) is re-scored here on the "
        "exact frozen hold-out split it was evaluated on in V0. No retraining occurs.",
        "",
        "## 2. Data provenance",
        "",
        "| Split | Rows | Event rate |",
        "| --- | ---: | ---: |",
    ]
    for split_name, rows in record["data"]["sizes"].items():
        rate = record["data"]["event_rates"][split_name]
        lines.append(f"| {split_name} | {rows:,} | {rate:.6f} |")
    lines += [
        "",
        f"Features: **{record['data']['n_features']}**",
        "",
        "| Artefact | SHA-256 |",
        "| --- | --- |",
    ]
    for key, digest in record["data"]["artifact_sha256"].items():
        lines.append(f"| {key} | `{digest}` |")
    lines.append(f"| {record['champion']['provenance']['file']} | "
                 f"`{record['champion']['provenance']['sha256']}` |")

    lines += [
        "",
        "## 3. Documented-vs-recomputed verification",
        "",
        "| Check | Documented (V0) | Recomputed | Delta | Status |",
        "| --- | ---: | ---: | ---: | :---: |",
    ]
    for check in record["verification"]["metrics"]:
        lines.append(
            f"| {check['check']} | {check['expected']:.16f} | {check['observed']:.16f} | "
            f"{check['delta']:.2e} | {check['status']} |"
        )
    for check in record["verification"]["shapes"]:
        lines.append(
            f"| {check['check']} | {check['expected']} | {check['observed']} | - | "
            f"{check['status']} |"
        )

    lines += [
        "",
        "## 4. Champion metrics",
        "",
        f"Decision threshold: `{record['experiment']['decision_threshold']}` "
        "(V0 default, no business justification - replaced in Phase 11).",
        "",
        "| Metric | Validation | Test |",
        "| --- | ---: | ---: |",
    ]
    for metric in (
        "roc_auc",
        "pr_auc",
        "brier",
        "log_loss",
        "ks",
        "gini",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "top_decile_event_rate",
        "top_decile_lift",
    ):
        lines.append(f"| {metric} | {_fmt(validation[metric])} | {_fmt(test[metric])} |")
    lines += [
        f"| confusion (TN/FP/FN/TP) | "
        f"{validation['tn']}/{validation['fp']}/{validation['fn']}/{validation['tp']} | "
        f"{test['tn']}/{test['fp']}/{test['fn']}/{test['tp']} |",
    ]

    boot = record["champion"].get("bootstrap_test_auc") or {}
    if boot:
        lines += [
            "",
            f"Test ROC-AUC 95% bootstrap CI "
            f"(**{int(boot['n_bootstrap'])}** resamples): "
            f"[{boot['ci_low']:.4f}, {boot['ci_high']:.4f}].",
        ]

    lines += [
        "",
        "## 5. Calibration warning",
        "",
        f"Mean predicted score on test = **{test['mean_predicted_score']:.4f}** against an "
        f"observed event rate of **{test['event_rate']:.4f}** "
        f"(bias **{test['calibration_bias']:+.4f}**).",
        "",
        "The V0 champion was fitted with `class_weight='balanced'` and never "
        "recalibrated. Its raw output ranks applicants but is **not** a probability "
        "and must not be reported as a probability of default. Phase 9 addresses this.",
        "",
        "## 6. V0 challengers on the same split",
        "",
    ]
    if record["challengers"]:
        lines += [
            "| Model | Val ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Brier | "
            "Test recall @0.50 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        ordered = sorted(
            record["challengers"].items(),
            key=lambda item: item[1]["test"]["roc_auc"],
            reverse=True,
        )
        champion_row = (
            f"| **{record['champion']['label']}** | {validation['roc_auc']:.6f} | "
            f"**{test['roc_auc']:.6f}** | {test['pr_auc']:.6f} | {test['brier']:.6f} | "
            f"{test['recall']:.6f} |"
        )
        lines.append(champion_row)
        for label, entry in ordered:
            lines.append(
                f"| {label} | {entry['validation']['roc_auc']:.6f} | "
                f"{entry['test']['roc_auc']:.6f} | {entry['test']['pr_auc']:.6f} | "
                f"{entry['test']['brier']:.6f} | {entry['test']['recall']:.6f} |"
            )
    else:
        lines.append("_Skipped: run without `--quick` to score the V0 challengers._")

    lines += [
        "",
        "## 7. Risk deciles (test, champion)",
        "",
        "| Decile | n | Events | Event rate | Lift | Cumulative capture |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in record["champion"]["test_deciles"]:
        lines.append(
            f"| {row['bin']} | {row['n']:,} | {row['events']:,} | {row['event_rate']:.4f} | "
            f"{row['lift']:.2f} | {row['cumulative_capture']:.4f} |"
        )

    lines += [
        "",
        "## 8. Scope of this record",
        "",
        "- This reproduces V0 **evaluation**, not V0 **training**: the notebooks were "
        "not re-executed, the persisted estimators were re-scored.",
        "- The V0 preprocessing that produced these matrices fitted imputation "
        "medians and label encoders on the full table before splitting "
        "(pre-split leakage). The frozen artefacts are kept as-is so the baseline "
        "stays comparable; the leakage-free rebuild is Phase 2-4.",
        "",
        "_Machine-readable version: `reports/baseline/baseline_metrics.json`._",
        "",
    ]

    md_path = PATHS.baseline_reports / "baseline_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="champion only: skip challenger scoring and the bootstrap CI",
    )
    args = parser.parse_args()

    record = run(quick=args.quick)
    json_path, md_path = write_outputs(record)
    logger.info("wrote %s", json_path)
    logger.info("wrote %s", md_path)
    logger.info("BASELINE STATUS: %s", record["status"])
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
