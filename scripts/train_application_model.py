"""Train the form-only risk model behind the CrediFlow portal.

    python scripts/train_application_model.py            # full Cash-loan population
    python scripts/train_application_model.py --sample 40000

Uses the canonical Home Credit split (train / validation / test), restricted to
Cash loans because the portal only offers instalment loans, and to the inputs the
application form collects (see ``credit_risk.lending.form_model``). The test split
is scored once, for the record; nothing is selected on it.

Outputs:
    artifacts/application_model/application_form_lgbm.joblib
    artifacts/application_model/manifest.json
    reports/application_model/metrics.json
    reports/application_model/metrics.md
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

import joblib
import numpy as np
import pandas as pd
from credit_risk.features.gold import gold_path
from credit_risk.lending import form_model as fm
from credit_risk.models.metrics import evaluate_scores
from credit_risk.pipelines.splits import ID_COLUMN, SPLIT_COLUMN, SPLIT_NAMES, load_splits
from credit_risk.utils.hashing import file_digest
from credit_risk.utils.logging import get_logger
from credit_risk.utils.seed import set_global_seed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

logger = get_logger(__name__)

SEED = 42
COLUMNS = [ID_COLUMN, "TARGET", "NAME_CONTRACT_TYPE", *fm.FEATURES]


def load_frames(sample: int | None) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    path = gold_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python scripts/build_gold.py` first")
    gold = pd.read_parquet(path, columns=COLUMNS)
    gold = gold[gold["NAME_CONTRACT_TYPE"] == "Cash loans"]
    merged = gold.merge(load_splits().frame, on=ID_COLUMN, how="inner", validate="1:1")
    if sample:
        merged = merged.sample(min(sample, len(merged)), random_state=SEED)
    frames: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    for name in SPLIT_NAMES:
        part = merged[merged[SPLIT_COLUMN] == name].reset_index(drop=True)
        x = fm.to_frame(part[list(fm.FEATURES)].to_dict("records"))
        frames[name] = (x, part["TARGET"].to_numpy(dtype=int))
    return frames


def monotonicity_violations(model: Any, x: pd.DataFrame) -> dict[str, int]:
    """Count rows where raising a constrained feature lowers the score (should be 0)."""
    sample = x.sample(min(2000, len(x)), random_state=SEED).reset_index(drop=True)
    base = model.predict_proba(sample[list(fm.FEATURES)])[:, 1]
    result: dict[str, int] = {}
    for name, direction in fm.MONOTONE.items():
        if direction == 0:
            continue
        shifted = sample.copy()
        spread = float(sample[name].std(skipna=True)) or 1.0
        shifted[name] = shifted[name] + spread
        moved = model.predict_proba(shifted[list(fm.FEATURES)])[:, 1]
        bad = (moved < base - 1e-9) if direction > 0 else (moved > base + 1e-9)
        result[name] = int(np.sum(bad & sample[name].notna().to_numpy()))
    return result


def band_table(policy: Any, scores: np.ndarray, y: np.ndarray) -> list[dict[str, Any]]:
    names = np.array([policy.band_for(float(s)).name for s in scores])
    rows = []
    for band in policy.bands:
        mask = names == band.name
        rows.append(
            {
                "band": band.name,
                "action": band.action,
                "share": float(mask.mean()),
                "default_rate": float(y[mask].mean()) if mask.any() else None,
                "upper_exclusive": None if band.upper == float("inf") else float(band.upper),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=int, default=None, help="subsample for a smoke run")
    args = parser.parse_args()
    set_global_seed(SEED)

    frames = load_frames(args.sample)
    x_train, y_train = frames["train"]
    x_valid, y_valid = frames["validation"]
    x_test, y_test = frames["test"]
    logger.info(
        "cash loans: train=%d validation=%d test=%d (event rate %.4f)",
        len(y_train),
        len(y_valid),
        len(y_test),
        y_train.mean(),
    )

    bundle = fm.fit((x_train, y_train), (x_valid, y_valid), seed=SEED)
    model, calibrator, policy = bundle["model"], bundle["calibrator"], bundle["policy"]

    def score(x: pd.DataFrame) -> np.ndarray:
        raw = model.predict_proba(x[list(fm.FEATURES)])[:, 1]
        return calibrator.predict(raw)

    s_valid, s_test = score(x_valid), score(x_test)
    reports = {
        "validation": evaluate_scores(y_valid, s_valid, dataset="validation").to_dict(),
        "test": evaluate_scores(y_test, s_test, dataset="test").to_dict(),
    }

    # Context for the headline AUC: what does the affordability ratio alone achieve,
    # and does a plain logistic regression on the same inputs do as well?
    ratio_auc = float(roc_auc_score(y_test, x_test["ANNUITY_INCOME_RATIO"].fillna(0)))
    numeric = list(fm.NUMERIC)
    medians = x_train[numeric].median()
    logistic = LogisticRegression(max_iter=500).fit(x_train[numeric].fillna(medians), y_train)
    logistic_auc = float(
        roc_auc_score(y_test, logistic.predict_proba(x_test[numeric].fillna(medians))[:, 1])
    )

    violations = monotonicity_violations(model, x_test)
    if any(violations.values()):
        raise SystemExit(f"monotonic constraints violated: {violations}")

    out = fm.artifact_dir()
    out.mkdir(parents=True, exist_ok=True)
    artifact = out / f"{fm.MODEL_NAME}.joblib"
    joblib.dump(bundle, artifact)
    digest = file_digest(artifact)
    manifest = {
        "name": fm.MODEL_NAME,
        "version": digest[:12],
        "artifact": artifact.name,
        "artifact_sha256": digest,
        "feature_schema_version": fm.FEATURE_SCHEMA_VERSION,
        "features": list(fm.FEATURES),
        "monotone_constraints": fm.MONOTONE,
        "calibration_method": "sigmoid (fitted on validation)",
        "policy": policy.to_dict() if hasattr(policy, "to_dict") else None,
        "training_rows": int(len(y_train)),
        "population": "Home Credit Cash loans, canonical split",
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    record = {
        "generated_at": manifest["trained_at"],
        "model_version": manifest["version"],
        "rows": {"train": len(y_train), "validation": len(y_valid), "test": len(y_test)},
        "reports": reports,
        "context": {
            "test_auc_instalment_to_income_ratio_alone": ratio_auc,
            "test_auc_logistic_regression_same_inputs": logistic_auc,
            "v1_champion_test_auc_for_reference": 0.7807,
        },
        "monotonicity_violations": violations,
        "bands_on_test": band_table(policy, s_test, y_test),
        "training_feature_range_p0.5_p99.5": {k: list(v) for k, v in bundle["clip"].items()},
        "disclaimer": (
            "SIMULATED. Trained on the public Home Credit dataset; not validated for any "
            "real lender, market or currency."
        ),
    }
    report_dir = Path(__file__).resolve().parents[1] / "reports" / "application_model"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    (report_dir / "metrics.md").write_text(render_markdown(record), encoding="utf-8")
    logger.info(
        "test ROC-AUC %.4f | ratio alone %.4f | logistic %.4f",
        reports["test"]["roc_auc"],
        ratio_auc,
        logistic_auc,
    )
    print(json.dumps({k: record[k] for k in ("model_version", "context")}, indent=2))
    for row in record["bands_on_test"]:
        print(row)
    return 0


def render_markdown(record: dict[str, Any]) -> str:
    test = record["reports"]["test"]
    lines = [
        "# Application-form model - evidence",
        "",
        f"Model `{record['model_version']}`, generated {record['generated_at']}.",
        "",
        "**SIMULATED.** Trained on the public Home Credit dataset (Cash loans) using only "
        "inputs the CrediFlow form collects. Not validated for any real lender, market "
        "or currency.",
        "",
        "## Held-out test performance",
        "",
        f"- ROC-AUC **{test['roc_auc']:.4f}**, PR-AUC {test['pr_auc']:.4f}, "
        f"Brier {test['brier']:.4f}, KS {test['ks']:.4f}",
        f"- calibration bias {test['calibration_bias']:+.5f}",
        f"- instalment-to-income ratio alone: ROC-AUC "
        f"{record['context']['test_auc_instalment_to_income_ratio_alone']:.4f}",
        f"- logistic regression on the same inputs: ROC-AUC "
        f"{record['context']['test_auc_logistic_regression_same_inputs']:.4f}",
        f"- V1 champion with all 234 features, for reference: "
        f"{record['context']['v1_champion_test_auc_for_reference']:.4f}",
        "",
        "## Policy bands on the test split",
        "",
        "| band | action | share of applicants | observed default rate |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in record["bands_on_test"]:
        rate = "n/a" if row["default_rate"] is None else f"{row['default_rate']:.2%}"
        lines.append(f"| {row['band']} | {row['action']} | {row['share']:.1%} | {rate} |")
    lines += [
        "",
        "Monotonic-constraint violations on 2,000 test rows: "
        + ", ".join(f"{k}={v}" for k, v in record["monotonicity_violations"].items()),
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
