"""Reproduce relational feature contribution under one split and one model setup."""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from credit_risk.config.paths import PATHS
from credit_risk.features.application import APPLICATION_FEATURES
from credit_risk.features.gold import gold_path, history_indicator
from credit_risk.features.policy import serving_frame
from credit_risk.features.specs import SILVER_BLOCKS
from credit_risk.pipelines.preprocessing import build_model_pipeline, infer_layout
from credit_risk.pipelines.splits import load_splits, split_frames
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "max_depth": 6,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_jobs": -1,
    "verbose": -1,
}


def run() -> dict[str, object]:
    frames = split_frames(pd.read_parquet(gold_path()), load_splits())
    derived = {feature.name for feature in APPLICATION_FEATURES}
    history = {feature.name for block in SILVER_BLOCKS for feature in block.kept}
    indicators = {history_indicator(block.name) for block in SILVER_BLOCKS}
    feature_sets = {
        "application_only": lambda columns: [
            c for c in columns if c not in derived | history | indicators
        ],
        "application_plus_derived": lambda columns: [
            c for c in columns if c not in history | indicators
        ],
        "full_relational": lambda columns: list(columns),
    }
    results = []
    for name, select in feature_sets.items():
        started = time.time()
        X_train, y_train = frames["train"]
        columns = select(serving_frame(X_train).columns)
        columns = [c for c in columns if c not in {"SK_ID_CURR", "TARGET"}]
        pipeline = build_model_pipeline(
            infer_layout(X_train.loc[:, columns]),
            LGBMClassifier(random_state=42, **PARAMS),
            kind="tree",
        )
        pipeline.fit(X_train.loc[:, columns], y_train)
        metrics = {}
        for split in ("validation", "test"):
            X, y = frames[split]
            metrics[split] = float(
                roc_auc_score(y, pipeline.predict_proba(X.loc[:, columns])[:, 1])
            )
        results.append(
            {
                "feature_set": name,
                "n_features": len(columns),
                "validation_roc_auc": metrics["validation"],
                "reporting_holdout_roc_auc": metrics["test"],
                "runtime_seconds": round(time.time() - started, 1),
            }
        )
    baseline = results[0]
    full = results[-1]
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "feature_policy_version": "feature-policy-v1",
        "protocol": "same split, preprocessing, LightGBM parameters and seed",
        "holdout_disclosure": "previously exposed during development; reporting holdout only",
        "results": results,
        "relational_lift_validation": full["validation_roc_auc"]
        - baseline["validation_roc_auc"],
        "relational_lift_reporting_holdout": full["reporting_holdout_roc_auc"]
        - baseline["reporting_holdout_roc_auc"],
    }


def main() -> None:
    record = run()
    output = PATHS.reports / "ablation"
    output.mkdir(parents=True, exist_ok=True)
    (output / "ablation.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    rows = record["results"]
    lines = [
        "# Relational feature ablation",
        "",
        "Same split, preprocessing, LightGBM parameters and seed in every row.",
        "The test partition is a previously exposed reporting holdout, not a pristine lockbox.",
        "",
        "| Feature set | Features | Validation ROC-AUC | Reporting holdout ROC-AUC |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['feature_set']} | {row['n_features']} | "
            f"{row['validation_roc_auc']:.6f} | {row['reporting_holdout_roc_auc']:.6f} |"
        )
    lines += [
        "",
        f"Relational lift on validation: **{record['relational_lift_validation']:+.6f}**.",
        "",
        "This is evidence of predictive contribution in this dataset, "
        "not causal or financial impact.",
    ]
    (output / "ablation.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
