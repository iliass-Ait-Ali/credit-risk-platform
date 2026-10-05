"""Phase 6 - train and fairly compare the champion/challenger field.

Every candidate is fitted on the identical training split through the identical
feature layout, evaluated with the identical metric suite, and persisted as a
complete pipeline (preprocessing + estimator) so it can score a raw applicant.

The test split is scored here for the record but plays no part in selection:
selection uses validation only, and the selection rule is written down before
the numbers are read (see `--help` and the generated report).

    python scripts/train_models.py                 # full field
    python scripts/train_models.py --only lightgbm # one candidate
    python scripts/train_models.py --sample 50000  # quick smoke run

Outputs:
    artifacts/models/<name>.joblib
    reports/models/benchmark.json
    reports/models/benchmark.md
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
from credit_risk.models.candidates import CANDIDATES, Candidate
from credit_risk.models.metrics import (
    bootstrap_auc_ci,
    evaluate_scores,
    paired_auc_difference_ci,
)
from credit_risk.pipelines.preprocessing import build_model_pipeline, infer_layout
from credit_risk.pipelines.splits import load_splits, split_frames
from credit_risk.utils.hashing import file_digest
from credit_risk.utils.logging import get_logger
from credit_risk.utils.seed import set_global_seed

logger = get_logger(__name__)

MODEL_DIR = "models"


def model_path(name: str) -> Path:
    return PATHS.artifacts / MODEL_DIR / f"{name}.joblib"


def load_data(sample: int | None, seed: int) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    path = gold_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python scripts/build_gold.py` first")
    gold = pd.read_parquet(path)
    assignment = load_splits()
    frames = split_frames(gold, assignment)
    if sample:
        rng = np.random.default_rng(seed)
        reduced: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
        for name, (X, y) in frames.items():
            size = min(sample, len(X))
            index = rng.choice(len(X), size=size, replace=False)
            reduced[name] = (X.iloc[index].reset_index(drop=True), y[index])
        return reduced
    return frames


def train_one(
    entry: Candidate,
    frames: dict[str, tuple[pd.DataFrame, np.ndarray]],
    seed: int,
    n_bootstrap: int,
) -> dict[str, Any]:
    X_train, y_train = frames["train"]
    layout = infer_layout(X_train)
    pipeline = build_model_pipeline(layout, entry.build(seed), kind=entry.pipeline_kind)

    started = time.time()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.time() - started

    reports: dict[str, Any] = {}
    scores: dict[str, np.ndarray] = {}
    for split in ("train", "validation", "test"):
        X, y = frames[split]
        t0 = time.time()
        score = pipeline.predict_proba(X)[:, 1]
        latency = time.time() - t0
        scores[split] = score
        reports[split] = evaluate_scores(
            y,
            score,
            dataset=split,
            threshold=0.5,
            extras={
                "predict_seconds": round(latency, 3),
                "rows_per_second": round(len(X) / latency, 1) if latency else None,
            },
        ).to_dict()

    path = model_path(entry.name)
    PATHS.ensure(path.parent)
    joblib.dump(pipeline, path)

    return {
        "validation_scores": scores["validation"],
        "name": entry.name,
        "family": entry.family,
        "pipeline_kind": entry.pipeline_kind,
        "rationale": entry.rationale,
        "params": entry.params,
        "layout": layout.to_dict(),
        "fit_seconds": round(fit_seconds, 2),
        "artifact_bytes": path.stat().st_size,
        "artifact_sha256": file_digest(path),
        "reports": reports,
        "bootstrap_validation_auc": bootstrap_auc_ci(
            frames["validation"][1], scores["validation"], n_bootstrap=n_bootstrap, seed=seed
        ),
        "overfitting_gap": round(
            reports["train"]["roc_auc"] - reports["validation"]["roc_auc"], 6
        ),
    }


def select_champion(
    models: list[dict[str, Any]], y_validation: np.ndarray, n_bootstrap: int, seed: int
) -> dict[str, Any]:
    """Selection rule, fixed before the numbers are read.

    1. Rank by **validation** ROC-AUC (the primary metric in the protocol).
    2. For each challenger, bootstrap the *paired* AUC difference against the
       leader on identical resampled rows. A challenger is statistically tied
       only when that interval contains zero.
    3. Among the tied set, prefer the smaller calibration bias, then faster
       inference, then the smaller artefact.

    The test split is not consulted. Step 2 is a paired test on purpose:
    comparing two independent CIs would call a 0.014 AUC gap a tie, because each
    interval is about +/-0.008 wide on 46,000 rows.
    """
    ranked = sorted(models, key=lambda m: -m["reports"]["validation"]["roc_auc"])
    leader = ranked[0]

    comparisons: list[dict[str, Any]] = []
    tied = [leader]
    for challenger in ranked[1:]:
        paired = paired_auc_difference_ci(
            y_validation,
            leader["validation_scores"],
            challenger["validation_scores"],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        comparisons.append(
            {
                "leader": leader["name"],
                "challenger": challenger["name"],
                "auc_difference": round(paired["difference"], 6),
                "ci_low": round(paired["ci_low"], 6),
                "ci_high": round(paired["ci_high"], 6),
                "significant": bool(paired["significant"]),
            }
        )
        if not paired["significant"]:
            tied.append(challenger)

    champion = min(
        tied,
        key=lambda m: (
            abs(m["reports"]["validation"]["calibration_bias"]),
            m["reports"]["validation"]["extras"]["predict_seconds"],
            m["artifact_bytes"],
        ),
    )
    return {
        "champion": champion["name"],
        "leader_by_auc": leader["name"],
        "statistically_tied": [model["name"] for model in tied],
        "paired_comparisons": comparisons,
        "rule": (
            "highest validation ROC-AUC; a challenger counts as tied only when the "
            "paired bootstrap CI of the AUC difference contains zero; ties then "
            "broken by calibration bias, inference latency, artefact size"
        ),
        "decided_on": "validation split only - the test split played no part",
    }


def run(only: str | None, sample: int | None) -> dict[str, Any]:
    config = load_experiment_config()
    set_global_seed(config.random_seed)
    started = time.time()

    frames = load_data(sample, config.random_seed)
    logger.info(
        "split sizes: train=%s validation=%s test=%s features=%s",
        f"{len(frames['train'][0]):,}",
        f"{len(frames['validation'][0]):,}",
        f"{len(frames['test'][0]):,}",
        frames["train"][0].shape[1],
    )

    selected = [c for c in CANDIDATES if only is None or c.name == only]
    if not selected:
        raise SystemExit(f"no candidate matches {only!r}")

    n_bootstrap = 200 if sample else config.n_bootstrap
    models: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for entry in selected:
        logger.info("training %s (%s pipeline)", entry.name, entry.pipeline_kind)
        try:
            result = train_one(entry, frames, config.random_seed, n_bootstrap)
        except Exception as error:  # noqa: BLE001 - a broken candidate must not
            # abort the whole benchmark, but it must be recorded, never hidden.
            logger.warning("  FAILED %s: %s: %s", entry.name, type(error).__name__, error)
            skipped.append(
                {"name": entry.name, "error": f"{type(error).__name__}: {error}"}
            )
            continue
        models.append(result)
        logger.info(
            "  val ROC-AUC=%.6f test=%.6f brier=%.4f bias=%+.4f fit=%.1fs",
            result["reports"]["validation"]["roc_auc"],
            result["reports"]["test"]["roc_auc"],
            result["reports"]["validation"]["brier"],
            result["reports"]["validation"]["calibration_bias"],
            result["fit_seconds"],
        )

    selection = (
        select_champion(models, frames["validation"][1], n_bootstrap, config.random_seed)
        if len(models) > 1
        else {
            "champion": models[0]["name"],
            "leader_by_auc": models[0]["name"],
            "statistically_tied": [models[0]["name"]],
            "paired_comparisons": [],
            "rule": "single explicitly requested restricted candidate",
            "decided_on": "validation split only - the test split played no part",
        }
    )
    for model in models:  # numpy arrays are not JSON-serialisable
        model.pop("validation_scores", None)
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - started, 1),
        "mode": f"sample={sample}" if sample else "full",
        "protocol": {
            "random_seed": config.random_seed,
            "primary_metric": config.primary_metric,
            "n_bootstrap": n_bootstrap,
            "class_weighting": "none - handled at the threshold instead (ADR-018)",
        },
        "sizes": {name: int(len(frames[name][0])) for name in frames},
        "models": models,
        "failed": skipped,
        "selection": selection,
        "status": "PASS" if models else "FAIL",
    }


def write_outputs(record: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = PATHS.reports / MODEL_DIR
    PATHS.ensure(out_dir)
    json_path = out_dir / "benchmark.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    models = sorted(
        record["models"], key=lambda m: -m["reports"]["validation"]["roc_auc"]
    )
    selection = record["selection"]

    lines: list[str] = [
        "# Champion / Challenger Benchmark",
        "",
        f"Generated: `{record['generated_at']}` | runtime: {record['runtime_seconds']}s | "
        f"mode: `{record['mode']}`",
        f"Status: **{record['status']}**",
        "",
        "Regenerate with `python scripts/train_models.py` (or `make train`).",
        "",
        "## 1. Protocol",
        "",
        f"- Split: train {record['sizes']['train']:,} / validation "
        f"{record['sizes']['validation']:,} / test {record['sizes']['test']:,}, "
        "stratified, seed 42.",
        "- Identical feature layout and identical preprocessing contract for every "
        "candidate; only the pipeline flavour differs (`tree` keeps NaNs and ordinal "
        "codes, `linear` imputes, one-hot encodes and scales).",
        f"- Class weighting: **{record['protocol']['class_weighting']}**.",
        "- Every preprocessing statistic is fitted inside the pipeline on the training "
        "split alone, so there is no pre-split leakage of the kind V0 had.",
        "",
        "## 2. Results",
        "",
        "| Model | Val ROC-AUC | Val 95% CI | Test ROC-AUC | Val PR-AUC | Brier | "
        "Calib. bias | KS | Fit (s) |",
        "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in models:
        validation = model["reports"]["validation"]
        test = model["reports"]["test"]
        ci = model["bootstrap_validation_auc"]
        marker = "**" if selection and model["name"] == selection.get("champion") else ""
        lines.append(
            f"| {marker}{model['name']}{marker} | {validation['roc_auc']:.6f} | "
            f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] | {test['roc_auc']:.6f} | "
            f"{validation['pr_auc']:.6f} | {validation['brier']:.6f} | "
            f"{validation['calibration_bias']:+.6f} | {validation['ks']:.4f} | "
            f"{model['fit_seconds']:.1f} |"
        )

    lines += [
        "",
        "## 3. Selection",
        "",
    ]
    if selection:
        lines += [
            f"**Champion: `{selection['champion']}`**",
            "",
            f"- Rule (fixed before the numbers were read): {selection['rule']}.",
            f"- Highest validation ROC-AUC: `{selection['leader_by_auc']}`.",
            "- Statistically tied with the leader (paired bootstrap CI of the AUC "
            "difference contains zero): "
            + ", ".join(f"`{name}`" for name in selection["statistically_tied"])
            + ".",
            f"- {selection['decided_on']}.",
            "",
            "A tie on discrimination is broken on calibration and cost, not on a third "
            "decimal place of AUC.",
            "",
            "### Paired comparisons against the leader",
            "",
            "Each row resamples both models on identical rows, so the shared sampling "
            "noise cancels. Comparing two independent CIs instead would call a 0.014 AUC "
            "gap a tie, because each interval is about +/-0.008 wide on 46,000 rows.",
            "",
            "| Challenger | AUC difference | 95% CI | Significant |",
            "| --- | ---: | :---: | :---: |",
        ]
        for comparison in selection["paired_comparisons"]:
            lines.append(
                f"| `{comparison['challenger']}` | {comparison['auc_difference']:+.6f} | "
                f"[{comparison['ci_low']:+.4f}, {comparison['ci_high']:+.4f}] | "
                f"{'yes' if comparison['significant'] else 'no (tied)'} |"
            )
        lines += [
        ]
    else:
        lines.append("_Single candidate run; no selection performed._")

    lines += [
        "",
        "## 4. Overfitting and cost",
        "",
        "| Model | Train ROC-AUC | Val ROC-AUC | Gap | Inference (rows/s) | Artefact |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in models:
        train = model["reports"]["train"]
        validation = model["reports"]["validation"]
        throughput = validation["extras"].get("rows_per_second")
        lines.append(
            f"| {model['name']} | {train['roc_auc']:.6f} | {validation['roc_auc']:.6f} | "
            f"{model['overfitting_gap']:+.6f} | "
            f"{throughput:,.0f} | {model['artifact_bytes'] / 1024**2:,.1f} MB |"
            if throughput
            else f"| {model['name']} | {train['roc_auc']:.6f} | "
            f"{validation['roc_auc']:.6f} | {model['overfitting_gap']:+.6f} | n/a | "
            f"{model['artifact_bytes'] / 1024**2:,.1f} MB |"
        )

    lines += [
        "",
        "## 5. Calibration status",
        "",
        "The `Calib. bias` column is `mean(score) - observed event rate` on validation. "
        "These models are unweighted, so the bias is already small - unlike the V0 "
        "champion, whose bias was **+0.311**. Phase 9 still runs a formal calibration "
        "comparison before any score is called a probability.",
        "",
        "## 6. Why each candidate is in the field",
        "",
        "| Model | Rationale |",
        "| --- | --- |",
    ]
    for model in sorted(record["models"], key=lambda m: m["name"]):
        lines.append(f"| `{model['name']}` | {model['rationale']} |")

    lines += [
        "",
        "## 7. Artefacts",
        "",
        "Each artefact is a complete pipeline (column alignment -> preprocessing -> "
        "estimator), so it scores a raw gold-schema applicant frame directly.",
        "",
        "| Model | SHA-256 |",
        "| --- | --- |",
    ]
    for model in models:
        lines.append(f"| `{model['name']}` | `{model['artifact_sha256']}` |")
    if record.get("failed"):
        lines += [
            "",
            "## 8. Candidates that failed to train",
            "",
            "Recorded rather than quietly dropped from the field:",
            "",
            "| Model | Error |",
            "| --- | --- |",
        ]
        for entry in record["failed"]:
            lines.append(f"| `{entry['name']}` | `{entry['error']}` |")

    lines += ["", "_Machine-readable version: `reports/models/benchmark.json`._", ""]

    md_path = out_dir / "benchmark.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="train a single candidate by name")
    parser.add_argument("--sample", type=int, help="subsample each split (smoke runs)")
    args = parser.parse_args()

    record = run(args.only, args.sample)
    for path in write_outputs(record):
        logger.info("wrote %s", path)
    if record["selection"]:
        logger.info("CHAMPION: %s", record["selection"]["champion"])
    logger.info("TRAINING STATUS: %s", record["status"])
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
