"""Controlled repeated-CV selection under the versioned feature policy.

The unrestricted candidate is a reference only. The serving champion is chosen
among restricted candidates using 5 folds across 3 fixed seeds. The reporting
holdout is scored once after selection and is explicitly not called a lockbox.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd
from credit_risk.calibration.calibrate import expected_calibration_error
from credit_risk.config.paths import PATHS
from credit_risk.features.gold import gold_path
from credit_risk.models.metrics import evaluate_scores
from credit_risk.pipelines.preprocessing import build_model_pipeline, infer_layout
from credit_risk.pipelines.splits import load_splits, split_frames
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

BASE_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "max_depth": 6,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_jobs": -1,
    "verbose": -1,
}


def candidates() -> list[dict[str, object]]:
    tuning_path = PATHS.reports / "tuning" / "study.json"
    tuned = json.loads(tuning_path.read_text(encoding="utf-8"))["best_params"]
    tuned.update({"n_jobs": -1, "verbose": -1})
    return [
        {
            "name": "unrestricted_reference",
            "restricted": False,
            "kind": "tree",
            "params": BASE_PARAMS,
        },
        {"name": "restricted_lightgbm", "restricted": True, "kind": "tree", "params": BASE_PARAMS},
        {"name": "restricted_tuned_lightgbm", "restricted": True, "kind": "tree", "params": tuned},
        {
            "name": "restricted_logistic",
            "restricted": True,
            "kind": "linear",
            "params": {"max_iter": 500},
        },
    ]


def make_pipeline(entry: dict[str, object], frame: pd.DataFrame, seed: int):
    excluded = None if entry["restricted"] else ("SK_ID_CURR", "TARGET")
    layout = infer_layout(frame) if excluded is None else infer_layout(frame, excluded=excluded)
    if entry["kind"] == "tree":
        estimator = LGBMClassifier(random_state=seed, **entry["params"])
    else:
        estimator = LogisticRegression(random_state=seed, **entry["params"])
    return build_model_pipeline(layout, estimator, kind=entry["kind"])


def run(folds: int, seeds: list[int]) -> dict[str, object]:
    frames = split_frames(pd.read_parquet(gold_path()), load_splits())
    X_dev = pd.concat([frames["train"][0], frames["validation"][0]], ignore_index=True)
    y_dev = np.concatenate([frames["train"][1], frames["validation"][1]])
    results = []
    for entry in candidates():
        fold_rows = []
        fitted = None
        for seed in seeds:
            splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            for fold, (train_idx, val_idx) in enumerate(splitter.split(X_dev, y_dev), 1):
                fitted = make_pipeline(entry, X_dev.iloc[train_idx], seed)
                fitted.fit(X_dev.iloc[train_idx], y_dev[train_idx])
                train_score = fitted.predict_proba(X_dev.iloc[train_idx])[:, 1]
                val_score = fitted.predict_proba(X_dev.iloc[val_idx])[:, 1]
                train_report = evaluate_scores(y_dev[train_idx], train_score, dataset="cv_train")
                val_report = evaluate_scores(y_dev[val_idx], val_score, dataset="cv_validation")
                fold_rows.append(
                    {
                        "seed": seed,
                        "fold": fold,
                        "roc_auc": val_report.roc_auc,
                        "log_loss": val_report.log_loss,
                        "ece": expected_calibration_error(
                            y_dev[val_idx], val_score
                        )[0],
                        "overfitting_gap": train_report.roc_auc - val_report.roc_auc,
                    }
                )
        assert fitted is not None
        buffer = io.BytesIO()
        joblib.dump(fitted, buffer)
        results.append(
            {
                "name": entry["name"],
                "eligible": bool(entry["restricted"]),
                "folds": fold_rows,
                "mean_roc_auc": float(np.mean([row["roc_auc"] for row in fold_rows])),
                "std_roc_auc": float(np.std([row["roc_auc"] for row in fold_rows], ddof=1)),
                "mean_log_loss": float(np.mean([row["log_loss"] for row in fold_rows])),
                "mean_ece": float(np.mean([row["ece"] for row in fold_rows])),
                "mean_overfitting_gap": float(
                    np.mean([row["overfitting_gap"] for row in fold_rows])
                ),
                "artifact_bytes": len(buffer.getvalue()),
            }
        )
    eligible = [row for row in results if row["eligible"]]
    leader_auc = max(row["mean_roc_auc"] for row in eligible)
    tied = [row for row in eligible if leader_auc - row["mean_roc_auc"] <= 0.002]
    champion = min(
        tied,
        key=lambda row: (
            row["mean_log_loss"],
            row["mean_ece"],
            row["mean_overfitting_gap"],
            row["artifact_bytes"],
        ),
    )
    entry = next(item for item in candidates() if item["name"] == champion["name"])
    final = make_pipeline(entry, X_dev, seeds[0])
    final.fit(X_dev, y_dev)
    X_test, y_test = frames["test"]
    holdout = evaluate_scores(
        y_test, final.predict_proba(X_test)[:, 1], dataset="reporting_holdout"
    ).to_dict()
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "evaluation_protocol": {"folds": folds, "seeds": seeds, "development_rows": len(X_dev)},
        "feature_policy_version": "feature-policy-v1",
        "selection_rule": (
            "highest mean CV ROC-AUC; within 0.002 use log-loss, ECE, "
            "overfitting gap, then artifact size"
        ),
        "candidates": results,
        "tied": [row["name"] for row in tied],
        "champion": champion["name"],
        "reporting_holdout": holdout,
        "holdout_disclosure": (
            "Earlier development exposed this partition; it is a reporting holdout, "
            "not a pristine lockbox."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 142, 242])
    args = parser.parse_args()
    record = run(args.folds, args.seeds)
    output = PATHS.reports / "model_selection"
    output.mkdir(parents=True, exist_ok=True)
    (output / "model_selection.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    lines = [
        "# Restricted model selection",
        "",
        f"Protocol: {args.folds} folds × {len(args.seeds)} seeds on train plus validation.",
        "The unrestricted model is a reference and cannot become champion.",
        "",
        "| Candidate | Eligible | Mean CV ROC-AUC | SD | Log-loss | ECE | Gap | Size MB |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in record["candidates"]:
        lines.append(
            f"| {row['name']} | {'yes' if row['eligible'] else 'reference'} | "
            f"{row['mean_roc_auc']:.6f} | {row['std_roc_auc']:.6f} | "
            f"{row['mean_log_loss']:.6f} | {row['mean_ece']:.6f} | "
            f"{row['mean_overfitting_gap']:.6f} | {row['artifact_bytes'] / 1024**2:.2f} |"
        )
    lines += [
        "",
        f"Selected restricted champion: **{record['champion']}**.",
        f"Reporting holdout ROC-AUC: **{record['reporting_holdout']['roc_auc']:.6f}**.",
        "",
        record["holdout_disclosure"],
    ]
    (output / "model_selection.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
