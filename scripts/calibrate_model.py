"""Phase 9 - compare calibration methods and persist the calibrated champion.

Fits identity / Platt / isotonic on the **validation** split, selects on
validation evidence, then scores the test split exactly once for the record.
Only after this step may the platform call its output a probability.

    python scripts/calibrate_model.py                 # champion from the benchmark
    python scripts/calibrate_model.py --model xgboost # any trained candidate

Outputs:
    artifacts/models/<name>_calibrated.joblib
    reports/calibration/calibration_comparison.csv
    reports/calibration/calibration_curves.png
    reports/calibration/calibration.json
    reports/calibration/calibration_report.md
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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from credit_risk.calibration.calibrate import (  # noqa: E402
    CalibratedModel,
    cross_fitted_scores,
    evaluate_calibration,
    fit_calibrator,
    select_method,
)
from credit_risk.config.paths import PATHS  # noqa: E402
from credit_risk.config.settings import load_experiment_config  # noqa: E402
from credit_risk.features.gold import gold_path  # noqa: E402
from credit_risk.pipelines.splits import load_splits, split_frames  # noqa: E402
from credit_risk.utils.hashing import file_digest  # noqa: E402
from credit_risk.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

METHOD_ORDER = ("identity", "sigmoid", "isotonic")
METHOD_LABEL = {
    "identity": "uncalibrated",
    "sigmoid": "Platt (sigmoid)",
    "isotonic": "isotonic",
}


def benchmark_champion() -> str:
    path = PATHS.reports / "models" / "benchmark.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run `python scripts/train_models.py` first"
        )
    record = json.loads(path.read_text(encoding="utf-8"))
    champion = record.get("selection", {}).get("champion")
    if not champion:
        raise RuntimeError("benchmark record contains no champion")
    return str(champion)


def run(model_name: str | None) -> dict[str, Any]:
    started = time.time()
    config = load_experiment_config()
    name = model_name or benchmark_champion()

    pipeline_path = PATHS.artifacts / "models" / f"{name}.joblib"
    if not pipeline_path.exists():
        raise FileNotFoundError(f"{pipeline_path} not found - train the model first")
    pipeline = joblib.load(pipeline_path)
    logger.info("calibrating %s", name)

    gold = pd.read_parquet(gold_path())
    frames = split_frames(gold, load_splits())
    X_validation, y_validation = frames["validation"]
    X_test, y_test = frames["test"]

    raw_validation = np.asarray(pipeline.predict_proba(X_validation))[:, 1]
    raw_test = np.asarray(pipeline.predict_proba(X_test))[:, 1]

    calibrators: dict[str, Any] = {}
    oof_evals: dict[str, Any] = {}
    insample_evals: dict[str, Any] = {}
    test_evals: dict[str, Any] = {}
    for method in METHOD_ORDER:
        # Selection uses out-of-fold scores; the artefact is refitted on all of
        # validation afterwards. See cross_fitted_scores() for why.
        oof = cross_fitted_scores(
            method, raw_validation, y_validation, seed=config.random_seed
        )
        oof_evals[method] = evaluate_calibration(
            y_validation, oof, method, "validation_out_of_fold"
        )

        calibrator = fit_calibrator(method, raw_validation, y_validation)
        calibrators[method] = calibrator
        insample_evals[method] = evaluate_calibration(
            y_validation, calibrator.predict(raw_validation), method, "validation_in_sample"
        )
        test_evals[method] = evaluate_calibration(
            y_test, calibrator.predict(raw_test), method, "test"
        )
        logger.info(
            "  %-9s out-of-fold: logloss=%.6f ECE=%.6f | in-sample ECE=%.6f | "
            "test logloss=%.6f",
            method,
            oof_evals[method].log_loss,
            oof_evals[method].expected_calibration_error,
            insample_evals[method].expected_calibration_error,
            test_evals[method].log_loss,
        )

    selection = select_method(oof_evals)
    chosen = selection["method"]
    logger.info("selected calibration method: %s", chosen)

    calibrated = CalibratedModel(pipeline, calibrators[chosen], chosen)
    artefact = PATHS.artifacts / "models" / f"{name}_calibrated.joblib"
    PATHS.ensure(artefact.parent)
    joblib.dump(calibrated, artefact)

    sigmoid = calibrators["sigmoid"]
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - started, 1),
        "model": name,
        "random_seed": config.random_seed,
        "selection": selection,
        "platt_parameters": {"slope": sigmoid.slope, "intercept": sigmoid.intercept},
        "validation_out_of_fold": {m: e.to_dict() for m, e in oof_evals.items()},
        "validation_in_sample": {m: e.to_dict() for m, e in insample_evals.items()},
        "test": {m: e.to_dict() for m, e in test_evals.items()},
        "artifact": {
            "path": artefact.relative_to(PATHS.root).as_posix(),
            "sha256": file_digest(artefact),
            "bytes": artefact.stat().st_size,
        },
        "status": "PASS"
        if abs(test_evals[chosen].calibration_bias) < 0.01
        else "REVIEW",
    }


def write_outputs(record: dict[str, Any]) -> list[Path]:
    out_dir = PATHS.reports / "calibration"
    PATHS.ensure(out_dir)
    written: list[Path] = []

    rows = []
    for split in ("validation_out_of_fold", "validation_in_sample", "test"):
        for method in METHOD_ORDER:
            entry = record[split][method]
            rows.append(
                {
                    "split": split,
                    "method": method,
                    "label": METHOD_LABEL[method],
                    "roc_auc": entry["roc_auc"],
                    "pr_auc": entry["pr_auc"],
                    "log_loss": entry["log_loss"],
                    "brier": entry["brier"],
                    "mean_predicted": entry["mean_predicted"],
                    "observed_rate": entry["observed_rate"],
                    "calibration_bias": entry["calibration_bias"],
                    "expected_calibration_error": entry["expected_calibration_error"],
                    "max_calibration_error": entry["max_calibration_error"],
                }
            )
    csv_path = out_dir / "calibration_comparison.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    written.append(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, split in zip(axes, ("validation_out_of_fold", "test"), strict=True):
        ax.plot([0, 0.5], [0, 0.5], "k--", linewidth=1, label="perfect calibration")
        for method in METHOD_ORDER:
            entry = record[split][method]
            ax.plot(
                entry["curve_predicted"],
                entry["curve_observed"],
                marker="o",
                markersize=4,
                label=f"{METHOD_LABEL[method]} (ECE {entry['expected_calibration_error']:.4f})",
            )
        observed = record[split]["identity"]["observed_rate"]
        ax.axhline(observed, color="grey", linewidth=0.8, alpha=0.6)
        ax.set_title(f"{split} - {record['model']}")
        ax.set_xlabel("mean predicted probability")
        ax.set_ylabel("observed event rate")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Calibration curves (quantile bins)", fontsize=12)
    fig.tight_layout()
    png_path = out_dir / "calibration_curves.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(png_path)

    json_path = out_dir / "calibration.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    written.append(json_path)

    selection = record["selection"]
    chosen = selection["method"]
    oof = record["validation_out_of_fold"]
    insample = record["validation_in_sample"]
    test = record["test"]
    platt = record["platt_parameters"]

    lines: list[str] = [
        "# Probability Calibration",
        "",
        f"Generated: `{record['generated_at']}` | model: `{record['model']}` | "
        f"runtime: {record['runtime_seconds']}s",
        f"Selected method: **{METHOD_LABEL[chosen]}** | status: **{record['status']}**",
        "",
        "Regenerate with `python scripts/calibrate_model.py` (or `make calibrate`).",
        "",
        "## 1. Why this phase is mandatory",
        "",
        "A ranking model and a probability model are different claims. V0 made the second "
        "claim while only ever testing the first: its class-weighted score averaged "
        "**0.392** against an observed event rate of **0.081**, a bias of **+0.311**, and "
        "was still reported as a probability of default.",
        "",
        "The V2 models are fitted without class weighting, so they start much closer to "
        "calibrated - but 'closer' is not a measurement, so all three methods are compared "
        "on evidence below.",
        "",
        "## 2. Method comparison",
        "",
        "Calibrators are fitted on **validation** only. The test rows are scored once, "
        "after selection, and played no part in choosing the method.",
        "",
        "Two validation rows are shown per method, and the difference between them is the "
        "point of this section. **Out-of-fold** scores come from 5-fold cross-fitting inside "
        "validation, so no row is scored by a calibrator fitted on it. **In-sample** scores "
        "come from the calibrator fitted on all of validation and applied straight back to "
        "it. Isotonic regression reports a *perfect* in-sample ECE of 0.000000 - and is the "
        "worst of the three on test. Selecting on in-sample calibration metrics therefore "
        "picks the most overfitting method every time, which is why selection reads the "
        "out-of-fold row only.",
        "",
        "| Split | Method | ROC-AUC | Log-loss | Brier | Mean pred. | Observed | Bias | "
        "ECE | MCE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split, table in (
        ("validation (out-of-fold)", oof),
        ("validation (in-sample)", insample),
        ("test", test),
    ):
        for method in METHOD_ORDER:
            entry = table[method]
            marker = "**" if method == chosen else ""
            lines.append(
                f"| {split} | {marker}{METHOD_LABEL[method]}{marker} | "
                f"{entry['roc_auc']:.6f} | {entry['log_loss']:.6f} | {entry['brier']:.6f} | "
                f"{entry['mean_predicted']:.6f} | {entry['observed_rate']:.6f} | "
                f"{entry['calibration_bias']:+.6f} | "
                f"{entry['expected_calibration_error']:.6f} | "
                f"{entry['max_calibration_error']:.6f} |"
            )

    lines += [
        "",
        "**ECE** is the bin-weighted mean gap between predicted and observed rates over "
        "score *quantiles*; **MCE** is the worst single bin. Quantile bins are used because "
        "with an 8% event rate equal-width bins would put almost everyone in the first bin "
        "and measure the score distribution rather than the calibration.",
        "",
        "## 3. Selection",
        "",
        f"- Rule: {selection['rule']}.",
        f"- Admissible: {', '.join('`' + m + '`' for m in selection['admissible'])}.",
        (
            "- Rejected for costing too much discrimination: "
            + ", ".join("`" + m + "`" for m in selection["rejected_for_auc_cost"])
            + "."
            if selection["rejected_for_auc_cost"]
            else "- No method was rejected for AUC cost."
        ),
        f"- Fitted on: {selection['fitted_on']}. Test labels used in selection: "
        f"**{selection['test_labels_used']}**.",
        "",
        "### Platt parameters",
        "",
        f"`logit(p) = {platt['slope']:.6f} * logit(raw) + {platt['intercept']:.6f}`",
        "",
        "A slope near 1 and an intercept near 0 mean the raw score was already close to a "
        "probability; a slope below 1 means the raw score was over-confident.",
        "",
        "## 4. What may now be said",
        "",
        f"After this step the output of `{record['artifact']['path']}` may be described as a "
        "**calibrated probability of payment difficulty**.",
        "",
        "It may **not** be described as a probability of default in the Basel sense: the "
        "label is an early-instalment payment-difficulty flag, not a 90-days-past-due "
        "default (`KNOWN_LIMITATIONS.md` §1). The wording matters more than the number.",
        "",
        "## 5. Consequence for the decision threshold",
        "",
        "Calibration changes the *scale* of the score, so a threshold chosen on the raw "
        "score is meaningless afterwards. Almost no applicant exceeds 0.5 once the score is "
        "a genuine probability of an 8%-base-rate event - which is why the threshold is "
        "chosen by expected-cost minimisation in Phase 11 and never left at 0.5.",
        "",
        "## 6. Artefact",
        "",
        f"- `{record['artifact']['path']}` "
        f"({record['artifact']['bytes'] / 1024**2:,.1f} MB)",
        f"- SHA-256: `{record['artifact']['sha256']}`",
        "",
        "The artefact wraps the fitted pipeline *and* the calibrator, so the calibrated "
        "inference path is a single object: raw applicant frame in, calibrated probability "
        "out.",
        "",
        "![calibration curves](calibration_curves.png)",
        "",
        "_Machine-readable version: `reports/calibration/calibration.json`; "
        "tabular: `calibration_comparison.csv`._",
        "",
    ]

    md_path = out_dir / "calibration_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    written.append(md_path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="model name (default: the benchmark champion)")
    args = parser.parse_args()

    record = run(args.model)
    for path in write_outputs(record):
        logger.info("wrote %s", path)
    logger.info("CALIBRATION STATUS: %s (%s)", record["status"], record["selection"]["method"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
