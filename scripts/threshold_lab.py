"""Phase 10/11 - choose a decision threshold on evidence and freeze the policy.

Sweeps every threshold on the **validation** split using the calibrated
champion, minimises a simulated expected cost, runs a sensitivity analysis over
the cost ratio, then persists a versioned policy object and reports what that
policy would do on the test split.

    python scripts/threshold_lab.py

Outputs:
    artifacts/policy/policy-v1.json
    reports/decisioning/threshold_sweep.csv
    reports/decisioning/sensitivity.csv
    reports/decisioning/threshold_curves.png
    reports/decisioning/threshold_lab.json
    reports/decisioning/threshold_report.md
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
import yaml  # noqa: E402
from credit_risk.config.paths import PATHS  # noqa: E402
from credit_risk.decisioning.policy import build_policy  # noqa: E402
from credit_risk.decisioning.threshold import (  # noqa: E402
    CostMatrix,
    optimal_threshold,
    sensitivity_analysis,
    threshold_sweep,
)
from credit_risk.features.gold import gold_path  # noqa: E402
from credit_risk.pipelines.splits import load_splits, split_frames  # noqa: E402
from credit_risk.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)


def load_policy_config() -> dict[str, Any]:
    with (PATHS.configs / "policy.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def calibrated_model_path() -> Path:
    record = json.loads(
        (PATHS.reports / "calibration" / "calibration.json").read_text(encoding="utf-8")
    )
    return PATHS.root / record["artifact"]["path"]


def run() -> dict[str, Any]:
    started = time.time()
    config = load_policy_config()
    costs = CostMatrix(**{k: v for k, v in config["costs"].items()})

    path = calibrated_model_path()
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run `python scripts/calibrate_model.py` first"
        )
    model = joblib.load(path)
    logger.info("threshold lab on %s", path.name)

    gold = pd.read_parquet(gold_path())
    frames = split_frames(gold, load_splits())
    X_validation, y_validation = frames["validation"]
    X_test, y_test = frames["test"]

    risk_validation = model.predict_risk(X_validation)
    risk_test = model.predict_risk(X_test)

    sweep = threshold_sweep(y_validation, risk_validation, costs)
    best = optimal_threshold(sweep)
    sensitivity = sensitivity_analysis(
        y_validation,
        risk_validation,
        ratios=tuple(config["sensitivity_ratios"]),
        false_positive_cost=costs.false_positive,
    )
    logger.info(
        "optimal threshold=%.4f recall=%.4f flag_rate=%.4f (default 0.50 flags %.4f)",
        best["threshold"],
        best["recall"],
        best["flag_rate"],
        best["default_threshold"]["flag_rate"],
    )

    review = best["threshold"]
    decline = min(review * float(config["decline_multiplier"]), 1.0)
    policy = build_policy(
        review_threshold=review,
        decline_threshold=decline,
        version=str(config["version"]),
        notes=(
            "review threshold chosen by expected-cost minimisation on the validation "
            "split with a simulated cost matrix; decline threshold is a multiple of it"
        ),
        metadata={
            "model_artifact": path.name,
            "cost_matrix": costs.to_dict(),
            "decline_multiplier": config["decline_multiplier"],
            "chosen_on": "validation split",
        },
    )

    policy_path = PATHS.artifacts / "policy" / f"{policy.version}.json"
    PATHS.ensure(policy_path.parent)
    policy_path.write_text(json.dumps(policy.to_dict(), indent=2), encoding="utf-8")

    validation_actions = policy.action_rates(risk_validation)
    test_actions = policy.action_rates(risk_test)

    test_sweep = threshold_sweep(y_test, risk_test, costs, np.array([review]))
    test_at_threshold = test_sweep.iloc[0]

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - started, 1),
        "model_artifact": path.name,
        "costs": costs.to_dict(),
        "optimal": best,
        "policy": policy.to_dict(),
        "policy_artifact": policy_path.relative_to(PATHS.root).as_posix(),
        "action_rates": {"validation": validation_actions, "test": test_actions},
        "test_at_threshold": {
            "threshold": float(test_at_threshold["threshold"]),
            "recall": float(test_at_threshold["recall"]),
            "precision": float(test_at_threshold["precision"]),
            "flag_rate": float(test_at_threshold["flag_rate"]),
            "cost_per_applicant": float(test_at_threshold["cost_per_applicant"]),
            "tn": int(test_at_threshold["tn"]),
            "fp": int(test_at_threshold["fp"]),
            "fn": int(test_at_threshold["fn"]),
            "tp": int(test_at_threshold["tp"]),
        },
        "sensitivity": sensitivity.to_dict(orient="records"),
        "sweep": sweep,
        "status": "PASS",
    }


def write_outputs(record: dict[str, Any]) -> list[Path]:
    out_dir = PATHS.reports / "decisioning"
    PATHS.ensure(out_dir)
    written: list[Path] = []

    sweep: pd.DataFrame = record.pop("sweep")
    thinned = sweep.iloc[::5].copy()
    sweep_path = out_dir / "threshold_sweep.csv"
    thinned.to_csv(sweep_path, index=False)
    written.append(sweep_path)

    sensitivity = pd.DataFrame(record["sensitivity"])
    sensitivity_path = out_dir / "sensitivity.csv"
    sensitivity.to_csv(sensitivity_path, index=False)
    written.append(sensitivity_path)

    best = record["optimal"]
    default = best["default_threshold"]
    view = sweep[sweep["threshold"] <= 0.6]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0][0]
    ax.plot(view["threshold"], view["cost_per_applicant"], color="crimson")
    ax.axvline(best["threshold"], color="black", linestyle="--", linewidth=1)
    ax.axvline(0.5, color="grey", linestyle=":", linewidth=1)
    ax.set_title("Simulated expected cost per applicant")
    ax.set_xlabel("threshold")
    ax.annotate(
        f"optimum {best['threshold']:.3f}",
        xy=(best["threshold"], best["cost_per_applicant"]),
        xytext=(best["threshold"] + 0.06, best["cost_per_applicant"] * 1.35),
        arrowprops={"arrowstyle": "->"},
        fontsize=9,
    )

    ax = axes[0][1]
    ax.plot(view["threshold"], view["recall"], label="recall (event capture)")
    ax.plot(view["threshold"], view["precision"], label="precision")
    ax.axvline(best["threshold"], color="black", linestyle="--", linewidth=1)
    ax.set_title("Recall vs precision")
    ax.set_xlabel("threshold")
    ax.legend()

    ax = axes[1][0]
    ax.plot(view["threshold"], view["approval_rate"], color="seagreen")
    ax.axvline(best["threshold"], color="black", linestyle="--", linewidth=1)
    ax.set_title("Simulated approval rate")
    ax.set_xlabel("threshold")

    ax = axes[1][1]
    ax.plot(sensitivity["fn_to_fp_ratio"], sensitivity["optimal_threshold"], marker="o")
    ax.set_xscale("log")
    ax.set_title("Optimal threshold vs assumed FN:FP cost ratio")
    ax.set_xlabel("false-negative cost / false-positive cost")
    ax.set_ylabel("optimal threshold")

    for row in axes:
        for cell in row:
            cell.grid(alpha=0.3)
    fig.suptitle(
        "Threshold lab - SIMULATED economics, not real banking costs", fontsize=12
    )
    fig.tight_layout()
    png_path = out_dir / "threshold_curves.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(png_path)

    json_path = out_dir / "threshold_lab.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    written.append(json_path)

    costs = record["costs"]
    policy = record["policy"]
    test = record["test_at_threshold"]

    population = int(
        sweep["tn"].iloc[0] + sweep["fp"].iloc[0] + sweep["fn"].iloc[0] + sweep["tp"].iloc[0]
    )
    default_cost_per_applicant = default["expected_cost"] / max(population, 1)

    lines: list[str] = [
        "# Threshold & Cost Lab",
        "",
        f"Generated: `{record['generated_at']}` | model: `{record['model_artifact']}` | "
        f"runtime: {record['runtime_seconds']}s",
        f"Chosen review threshold: **{best['threshold']:.4f}** | policy: "
        f"`{policy['version']}`",
        "",
        "> **SIMULATED ECONOMICS.** The cost matrix below is invented and configurable. "
        "It demonstrates a method; it is not this or any lender's real cost structure, "
        "and no figure here is a real monetary amount.",
        "",
        "Regenerate with `python scripts/threshold_lab.py` (or `make threshold`).",
        "",
        "## 1. Why 0.50 had to go",
        "",
        "V0 used 0.50 because it is scikit-learn's default. Once the score is a genuine "
        "calibrated probability of an event with an 8% base rate, 0.50 means "
        "\"more likely than not to default\" - a bar almost nobody clears.",
        "",
        "| | Threshold | Recall | Flag rate | Cost per applicant |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| default (V0) | {default['threshold']:.4f} | {default['recall']:.4f} | "
        f"{default['flag_rate']:.4f} | {default_cost_per_applicant:.6f} |",
        f"| cost-optimal | {best['threshold']:.4f} | {best['recall']:.4f} | "
        f"{best['flag_rate']:.4f} | {best['cost_per_applicant']:.6f} |",
        "",
        f"Moving from 0.50 to {best['threshold']:.4f} reduces the simulated expected cost by "
        f"**{best['cost_saving_share']:.1%}**.",
        "",
        "## 2. The cost assumption",
        "",
        "| Outcome | Simulated cost |",
        "| --- | ---: |",
        f"| false negative (accepted, then payment difficulty) | {costs['false_negative']} |",
        f"| false positive (refused, would have repaid) | {costs['false_positive']} |",
        f"| true positive / true negative | {costs['true_positive']} / "
        f"{costs['true_negative']} |",
        "",
        f"Ratio: a missed default is assumed **{costs['ratio_fn_to_fp']:.0f}x** worse than a "
        "lost good customer. That single assumption drives the entire result, which is why "
        "§4 shows how the answer moves when it changes.",
        "",
        "## 3. Simulated policy",
        "",
        f"`{policy['version']}` - review at **{policy['review_threshold']:.4f}**, "
        f"decline at **{policy['decline_threshold']:.4f}**.",
        "",
        "| Band | Upper bound (exclusive) | Simulated action | Meaning |",
        "| --- | ---: | --- | --- |",
    ]
    for band in policy["bands"]:
        upper = "∞" if band["upper_exclusive"] == float("inf") else f"{band['upper_exclusive']:.4f}"
        lines.append(
            f"| {band['band']} | {upper} | `{band['action']}` | {band['description']} |"
        )

    lines += [
        "",
        "| Split | ACCEPT | MANUAL_REVIEW | DECLINE |",
        "| --- | ---: | ---: | ---: |",
    ]
    for split, rates in record["action_rates"].items():
        lines.append(
            f"| {split} | {rates['ACCEPT']:.1%} | {rates['MANUAL_REVIEW']:.1%} | "
            f"{rates['DECLINE']:.1%} |"
        )

    lines += [
        "",
        "The model and the policy are separate objects: the model emits a probability, the "
        "policy maps it to a band and a simulated action. Changing appetite means shipping a "
        "new policy version, not retraining.",
        "",
        "## 4. Sensitivity to the cost ratio",
        "",
        "The honest way to present a threshold derived from an invented cost matrix: show "
        "that the method is sound and that the answer depends on an assumption this dataset "
        "cannot supply.",
        "",
        "| FN:FP ratio | Optimal threshold | Recall | Precision | Flag rate | Cost/applicant |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in record["sensitivity"]:
        lines.append(
            f"| {row['fn_to_fp_ratio']:.0f} | {row['optimal_threshold']:.4f} | "
            f"{row['recall']:.4f} | {row['precision']:.4f} | {row['flag_rate']:.4f} | "
            f"{row['cost_per_applicant']:.6f} |"
        )

    lines += [
        "",
        "## 5. Held-out confirmation",
        "",
        f"Applying the validation-chosen threshold {test['threshold']:.4f} to the test split "
        "once:",
        "",
        "| Metric | Test |",
        "| --- | ---: |",
        f"| recall | {test['recall']:.4f} |",
        f"| precision | {test['precision']:.4f} |",
        f"| flag rate | {test['flag_rate']:.4f} |",
        f"| cost per applicant | {test['cost_per_applicant']:.6f} |",
        f"| confusion TN/FP/FN/TP | {test['tn']:,} / {test['fp']:,} / {test['fn']:,} / "
        f"{test['tp']:,} |",
        "",
        "The threshold was chosen on validation and applied unchanged to test; the test split "
        "played no part in choosing it.",
        "",
        "## 6. Artefacts",
        "",
        f"- Policy: `{record['policy_artifact']}` (versioned, loadable by the API)",
        "- Sweep: `reports/decisioning/threshold_sweep.csv` (every 5th threshold)",
        "- Sensitivity: `reports/decisioning/sensitivity.csv`",
        "",
        "![threshold curves](threshold_curves.png)",
        "",
    ]

    md_path = out_dir / "threshold_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    written.append(md_path)
    return written


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    record = run()
    for path in write_outputs(record):
        logger.info("wrote %s", path)
    logger.info("THRESHOLD LAB STATUS: %s", record["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
