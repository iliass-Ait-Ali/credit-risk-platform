"""Feature-group ablation: relational history and the opaque EXT_SOURCE scores.

Every arm uses the same split, preprocessing, LightGBM parameters and seed. Each
arm is fitted on train and scored on validation (with a paired bootstrap interval
for its AUC difference from the full model) and on the reporting holdout, then
re-estimated by stratified K-fold CV on train+validation so the differences come
with a spread rather than a single split.

    python scripts/ablation.py
    python scripts/ablation.py --cv-folds 0     # skip the CV re-estimate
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

import numpy as np
import pandas as pd
from credit_risk.config.paths import PATHS
from credit_risk.fairness.subgroups import disparity_summary, subgroup_metrics
from credit_risk.features.application import APPLICATION_FEATURES
from credit_risk.features.gold import gold_path, history_indicator
from credit_risk.features.policy import serving_frame
from credit_risk.features.specs import SILVER_BLOCKS
from credit_risk.models.metrics import calibration_summary, paired_auc_difference_ci
from credit_risk.pipelines.preprocessing import build_model_pipeline, infer_layout
from credit_risk.pipelines.splits import load_splits, split_frames
from lightgbm import LGBMClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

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

# The three raw scores plus the four application features derived from them.
EXT_SOURCE_PREFIX = "EXT_SOURCE"
EXPECTED_EXT_INPUTS = 7


def feature_sets(columns: list[str]) -> dict[str, list[str]]:
    derived = {feature.name for feature in APPLICATION_FEATURES}
    history = {feature.name for block in SILVER_BLOCKS for feature in block.kept}
    indicators = {history_indicator(block.name) for block in SILVER_BLOCKS}
    ext = {c for c in columns if c.startswith(EXT_SOURCE_PREFIX)}
    if len(ext) != EXPECTED_EXT_INPUTS:
        raise ValueError(f"expected {EXPECTED_EXT_INPUTS} EXT_SOURCE inputs, found {sorted(ext)}")
    return {
        "application_only": [c for c in columns if c not in derived | history | indicators],
        "application_plus_derived": [c for c in columns if c not in history | indicators],
        "full_relational": list(columns),
        "no_ext_source": [c for c in columns if c not in ext],
        "ext_only": sorted(ext),
    }


def fit(X: pd.DataFrame, y: Any, columns: list[str]) -> Any:
    pipeline = build_model_pipeline(
        infer_layout(X.loc[:, columns]),
        LGBMClassifier(random_state=42, **PARAMS),
        kind="tree",
    )
    return pipeline.fit(X.loc[:, columns], y)


def review_threshold() -> float:
    record = json.loads(
        (PATHS.reports / "decisioning" / "threshold_lab.json").read_text(encoding="utf-8")
    )
    return float(record["policy"]["review_threshold"])


def cross_validate(
    frames: dict[str, tuple[pd.DataFrame, Any]],
    arms: dict[str, list[str]],
    folds: int,
) -> dict[str, Any]:
    """K-fold AUC per arm on train+validation; the holdout is never touched."""
    X = pd.concat([frames["train"][0], frames["validation"][0]], ignore_index=True)
    y = np.concatenate([np.asarray(frames["train"][1]), np.asarray(frames["validation"][1])])
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scores: dict[str, list[float]] = {name: [] for name in arms}
    for fold, (fit_index, score_index) in enumerate(splitter.split(X, y), start=1):
        started = time.time()
        for name, columns in arms.items():
            model = fit(X.iloc[fit_index], y[fit_index], columns)
            risk = model.predict_proba(X.iloc[score_index].loc[:, columns])[:, 1]
            scores[name].append(float(roc_auc_score(y[score_index], risk)))
        print(f"cv fold {fold}/{folds} done in {time.time() - started:.0f}s", flush=True)

    full = np.asarray(scores["full_relational"])
    summary = {}
    for name, values in scores.items():
        auc = np.asarray(values)
        delta = auc - full
        summary[name] = {
            "fold_auc": values,
            "auc_mean": float(auc.mean()),
            "auc_sd": float(auc.std(ddof=1)),
            "delta_vs_full_mean": float(delta.mean()),
            "delta_vs_full_sd": float(delta.std(ddof=1)),
            "delta_vs_full_min": float(delta.min()),
            "delta_vs_full_max": float(delta.max()),
        }
    return {
        "folds": folds,
        "rows": int(len(X)),
        "protocol": f"stratified {folds}-fold on train+validation, seed 42",
        "arms": summary,
    }


def run(cv_folds: int) -> dict[str, Any]:
    frames = split_frames(pd.read_parquet(gold_path()), load_splits())
    X_train, y_train = frames["train"]
    columns = [
        c for c in serving_frame(X_train).columns if c not in {"SK_ID_CURR", "TARGET"}
    ]
    arms = feature_sets(columns)
    threshold = review_threshold()

    results = []
    validation_scores: dict[str, np.ndarray] = {}
    for name, selected in arms.items():
        started = time.time()
        model = fit(X_train, y_train, selected)
        scores = {
            split: model.predict_proba(frames[split][0].loc[:, selected])[:, 1]
            for split in ("validation", "test")
        }
        validation_scores[name] = scores["validation"]
        y_validation = frames["validation"][1]
        calibration = calibration_summary(y_validation, scores["validation"])
        results.append(
            {
                "feature_set": name,
                "n_features": len(selected),
                "validation_roc_auc": float(roc_auc_score(y_validation, scores["validation"])),
                "reporting_holdout_roc_auc": float(
                    roc_auc_score(frames["test"][1], scores["test"])
                ),
                "validation_brier": float(brier_score_loss(y_validation, scores["validation"])),
                "validation_calibration_bias": calibration["calibration_bias"],
                "runtime_seconds": round(time.time() - started, 1),
            }
        )
        print(f"{name}: validation AUC {results[-1]['validation_roc_auc']:.6f}", flush=True)

    y_validation = frames["validation"][1]
    for row in results:
        paired = paired_auc_difference_ci(
            y_validation,
            validation_scores[row["feature_set"]],
            validation_scores["full_relational"],
        )
        row["validation_delta_vs_full"] = {
            "difference": paired["difference"],
            "ci_low": paired["ci_low"],
            "ci_high": paired["ci_high"],
            "significant": bool(paired["significant"]),
        }

    X_validation = frames["validation"][0]
    subgroups = {}
    for name in ("full_relational", "no_ext_source"):
        summary = disparity_summary(
            subgroup_metrics(X_validation, y_validation, validation_scores[name], threshold)
        )
        subgroups[name] = summary[
            ["attribute", "flag_rate_gap", "four_fifths_ratio", "auc_gap", "tpr_gap"]
        ].to_dict(orient="records")

    by_name = {row["feature_set"]: row for row in results}
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "feature_policy_version": "feature-policy-v1",
        "protocol": "same split, preprocessing, LightGBM parameters and seed",
        "holdout_disclosure": "previously exposed during development; reporting holdout only",
        "ext_source_inputs": arms["ext_only"],
        "results": results,
        "relational_lift_validation": by_name["full_relational"]["validation_roc_auc"]
        - by_name["application_only"]["validation_roc_auc"],
        "relational_lift_reporting_holdout": by_name["full_relational"][
            "reporting_holdout_roc_auc"
        ]
        - by_name["application_only"]["reporting_holdout_roc_auc"],
        "ext_source_dependence_validation": by_name["full_relational"]["validation_roc_auc"]
        - by_name["no_ext_source"]["validation_roc_auc"],
        "subgroups_validation": {"threshold": threshold, **subgroups},
        "cross_validation": cross_validate(frames, arms, cv_folds) if cv_folds else None,
    }


def write_report(record: dict[str, Any]) -> str:
    rows = record["results"]
    lines = [
        "# Feature-group ablation",
        "",
        "Same split, preprocessing, LightGBM parameters and seed in every row.",
        "The test partition is a previously exposed reporting holdout, not a pristine lockbox.",
        "",
        "## 1. Single split",
        "",
        "Δ is the arm's validation AUC minus the full model's, on the same rows, with a "
        "1,000-resample paired bootstrap 95% interval.",
        "",
        "| Feature set | Features | Validation ROC-AUC | Δ vs full [95% CI] | "
        "Reporting holdout ROC-AUC | Validation Brier | Calibration bias |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        delta = row["validation_delta_vs_full"]
        delta_text = (
            "-"
            if row["feature_set"] == "full_relational"
            else f"{delta['difference']:+.4f} [{delta['ci_low']:+.4f}, {delta['ci_high']:+.4f}]"
        )
        lines.append(
            f"| {row['feature_set']} | {row['n_features']} | "
            f"{row['validation_roc_auc']:.6f} | {delta_text} | "
            f"{row['reporting_holdout_roc_auc']:.6f} | {row['validation_brier']:.6f} | "
            f"{row['validation_calibration_bias']:+.5f} |"
        )
    lines += [
        "",
        f"Relational lift on validation: **{record['relational_lift_validation']:+.6f}**.",
        "",
        f"Dependence on the EXT_SOURCE scores on validation: removing the "
        f"{len(record['ext_source_inputs'])} EXT_SOURCE inputs ("
        + ", ".join(f"`{name}`" for name in record["ext_source_inputs"])
        + f") costs **{record['ext_source_dependence_validation']:.4f}** AUC.",
        "",
    ]

    cv = record.get("cross_validation")
    if cv:
        lines += [
            "## 2. Cross-validated re-estimate",
            "",
            f"{cv['protocol']} ({cv['rows']:,} rows). Δ is computed fold by fold against the "
            "full model fitted on the same fold.",
            "",
            "| Feature set | Mean AUC ± SD | Mean Δ vs full ± SD | Δ range across folds |",
            "| --- | ---: | ---: | ---: |",
        ]
        for name, arm in cv["arms"].items():
            delta = (
                "-"
                if name == "full_relational"
                else f"{arm['delta_vs_full_mean']:+.4f} ± {arm['delta_vs_full_sd']:.4f}"
            )
            spread = (
                "-"
                if name == "full_relational"
                else f"[{arm['delta_vs_full_min']:+.4f}, {arm['delta_vs_full_max']:+.4f}]"
            )
            lines.append(
                f"| {name} | {arm['auc_mean']:.4f} ± {arm['auc_sd']:.4f} | {delta} | {spread} |"
            )
        lines.append("")

    subgroups = record["subgroups_validation"]
    full = {row["attribute"]: row for row in subgroups["full_relational"]}
    lines += [
        f"## {3 if cv else 2}. Subgroup behaviour without EXT_SOURCE",
        "",
        f"Validation split, both models cut at the served review threshold "
        f"{subgroups['threshold']:.4f}. A four-fifths ratio below 0.8 trips the screen.",
        "",
        "| Attribute | Four-fifths ratio: full | without EXT | AUC gap: full | without EXT |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in subgroups["no_ext_source"]:
        base = full[row["attribute"]]
        lines.append(
            f"| {row['attribute']} | {base['four_fifths_ratio']:.3f} | "
            f"{row['four_fifths_ratio']:.3f} | {base['auc_gap']:.3f} | {row['auc_gap']:.3f} |"
        )
    lines += [
        "",
        "The EXT_SOURCE scores come from undocumented external sources. The no-EXT arm is "
        "reported as an alternative operating mode for transparency, not as a proposed "
        "champion.",
        "",
        "This is evidence of predictive contribution in this dataset, "
        "not causal or financial impact.",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()

    record = run(args.cv_folds)
    output = PATHS.reports / "ablation"
    output.mkdir(parents=True, exist_ok=True)
    (output / "ablation.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    (output / "ablation.md").write_text(write_report(record), encoding="utf-8")


if __name__ == "__main__":
    main()
