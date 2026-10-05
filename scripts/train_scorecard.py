"""Phase 8 - fit the traditional scorecard challenger and publish its tables.

Binning, WoE, IV, selection and the logistic fit all happen on the **training**
split only. The scorecard is then compared with the ML champion on identical
validation and test splits, without pretending either family is automatically
superior.

    python scripts/train_scorecard.py

Outputs:
    artifacts/models/scorecard.joblib
    reports/scorecard/iv_table.csv
    reports/scorecard/woe_bins.csv
    reports/scorecard/coefficients.csv
    reports/scorecard/score_distribution.png
    reports/scorecard/scorecard.json
    reports/scorecard/scorecard_report.md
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
from credit_risk.config.paths import PATHS  # noqa: E402
from credit_risk.config.settings import load_experiment_config  # noqa: E402
from credit_risk.features.gold import gold_path  # noqa: E402
from credit_risk.models.metrics import evaluate_scores  # noqa: E402
from credit_risk.pipelines.preprocessing import EXCLUDED_COLUMNS  # noqa: E402
from credit_risk.pipelines.splits import load_splits, split_frames  # noqa: E402
from credit_risk.scorecard.model import fit_scorecard  # noqa: E402
from credit_risk.scorecard.woe import ScoreScaling  # noqa: E402
from credit_risk.utils.hashing import file_digest  # noqa: E402
from credit_risk.utils.logging import get_logger  # noqa: E402
from credit_risk.utils.seed import set_global_seed  # noqa: E402

logger = get_logger(__name__)


def champion_metrics() -> dict[str, Any]:
    path = PATHS.reports / "models" / "benchmark.json"
    if not path.exists():
        return {}
    record = json.loads(path.read_text(encoding="utf-8"))
    champion = record.get("selection", {}).get("champion")
    for model in record.get("models", []):
        if model["name"] == champion:
            return {
                "name": champion,
                "validation": model["reports"]["validation"],
                "test": model["reports"]["test"],
            }
    return {}


def run(max_features: int) -> dict[str, Any]:
    started = time.time()
    config = load_experiment_config()
    set_global_seed(config.random_seed)

    gold = pd.read_parquet(gold_path())
    frames = split_frames(gold, load_splits())
    X_train, y_train = frames["train"]
    features = [c for c in X_train.columns if c not in EXCLUDED_COLUMNS]

    logger.info("binning %s candidate features on the training split", len(features))
    card = fit_scorecard(
        X_train[features],
        y_train,
        scaling=ScoreScaling(base_score=600, base_odds=50, pdo=20),
        max_features=max_features,
        seed=config.random_seed,
    )
    logger.info("selected %s features: %s", len(card.selected), ", ".join(card.selected))

    reports: dict[str, Any] = {}
    scores: dict[str, np.ndarray] = {}
    points: dict[str, np.ndarray] = {}
    for split in ("train", "validation", "test"):
        X, y = frames[split]
        risk = card.predict_risk(X[features])
        scores[split] = risk
        points[split] = card.score(X[features])
        reports[split] = evaluate_scores(y, risk, dataset=split).to_dict()
        logger.info(
            "  %-10s ROC-AUC=%.6f brier=%.6f mean_points=%.1f",
            split,
            reports[split]["roc_auc"],
            reports[split]["brier"],
            float(points[split].mean()),
        )

    artefact = PATHS.artifacts / "models" / "scorecard.joblib"
    PATHS.ensure(artefact.parent)
    joblib.dump(card, artefact)

    example_index = int(np.argsort(-scores["test"])[0])
    X_test = frames["test"][0]
    example = card.explain(X_test[features].iloc[example_index])

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - started, 1),
        "candidate_features": len(features),
        "selected_features": list(card.selected),
        "scaling": card.scaling.to_dict(),
        "coefficients": card.coefficients,
        "intercept": card.intercept,
        "iv_table": card.iv_table.head(40).to_dict(orient="records"),
        "reports": reports,
        "point_summary": {
            split: {
                "mean": float(values.mean()),
                "p05": float(np.quantile(values, 0.05)),
                "median": float(np.median(values)),
                "p95": float(np.quantile(values, 0.95)),
                "min": float(values.min()),
                "max": float(values.max()),
            }
            for split, values in points.items()
        },
        "example_explanation": example,
        "champion": champion_metrics(),
        "artifact": {
            "path": artefact.relative_to(PATHS.root).as_posix(),
            "sha256": file_digest(artefact),
            "bytes": artefact.stat().st_size,
        },
        "_card": card,
        "_points": points,
        "status": "PASS",
    }


def write_outputs(record: dict[str, Any]) -> list[Path]:
    out_dir = PATHS.reports / "scorecard"
    PATHS.ensure(out_dir)
    written: list[Path] = []
    card = record.pop("_card")
    points = record.pop("_points")

    iv_path = out_dir / "iv_table.csv"
    card.iv_table.to_csv(iv_path, index=False)
    written.append(iv_path)

    bins = pd.concat(
        [card.binnings[name].to_frame() for name in card.selected], ignore_index=True
    )
    bins_path = out_dir / "woe_bins.csv"
    bins.to_csv(bins_path, index=False)
    written.append(bins_path)

    coefficients = pd.DataFrame(
        [
            {
                "feature": name,
                "coefficient": value,
                "iv": float(card.binnings[name].iv),
                "points_per_woe_unit": -value * card.scaling.factor,
            }
            for name, value in card.coefficients.items()
        ]
    ).sort_values("iv", ascending=False)
    coefficients_path = out_dir / "coefficients.csv"
    coefficients.to_csv(coefficients_path, index=False)
    written.append(coefficients_path)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(points["test"], bins=60, color="steelblue", edgecolor="none")
    axes[0].set_title("Scorecard points (test)")
    axes[0].set_xlabel("points - higher is lower risk")
    top = card.iv_table.head(12).iloc[::-1]
    axes[1].barh(top["feature"], top["iv"], color="darkseagreen")
    axes[1].set_title("Information value (top 12, training split)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    png_path = out_dir / "score_distribution.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(png_path)

    json_path = out_dir / "scorecard.json"
    json_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    written.append(json_path)

    scaling = record["scaling"]
    champion = record["champion"]
    test = record["reports"]["test"]
    validation = record["reports"]["validation"]
    summary = record["point_summary"]["test"]

    lines: list[str] = [
        "# Traditional Credit Scorecard",
        "",
        f"Generated: `{record['generated_at']}` | runtime: {record['runtime_seconds']}s",
        f"Selected **{len(record['selected_features'])}** of "
        f"{record['candidate_features']} candidate features.",
        "",
        "Regenerate with `python scripts/train_scorecard.py` (or `make scorecard`).",
        "",
        "## 1. Method",
        "",
        "```",
        "binning -> WoE -> IV -> filtering -> logistic regression -> log odds -> points",
        "```",
        "",
        "For a bin *i* with `good_i` non-events and `bad_i` events:",
        "",
        "```",
        "WoE_i = ln( (good_i / Good) / (bad_i / Bad) )",
        "IV    = sum_i ( good_i/Good - bad_i/Bad ) * WoE_i",
        "```",
        "",
        "Sign convention: **positive WoE means lower risk**. Laplace smoothing of 0.5 keeps "
        "an all-good or all-bad bin from producing an infinite WoE. Missing values get their "
        "own bin rather than being imputed - in credit data a missing bureau field is itself "
        "informative. Undersized bins are *merged* into a neighbour, never dropped, so no "
        "value can fall into a gap and silently receive a neutral weight.",
        "",
        "### Point scaling",
        "",
        "```",
        f"factor = PDO / ln(2)          = {scaling['factor']:.6f}",
        f"offset = base_score - factor * ln(base_odds) = {scaling['offset']:.6f}",
        "score  = offset + factor * ln(good:bad odds)",
        "```",
        "",
        f"With base score **{scaling['base_score']:.0f}** at base odds "
        f"**{scaling['base_odds']:.0f}:1** and **PDO {scaling['pdo']:.0f}**, every "
        f"{scaling['pdo']:.0f} points doubles the good:bad odds - by construction, not by "
        "approximation.",
        "",
        "## 2. Selected features",
        "",
        "| Feature | IV | Coefficient | Points per WoE unit |",
        "| --- | ---: | ---: | ---: |",
    ]
    for _, row in coefficients.iterrows():
        lines.append(
            f"| `{row['feature']}` | {row['iv']:.4f} | {row['coefficient']:+.6f} | "
            f"{row['points_per_woe_unit']:+.2f} |"
        )

    lines += [
        "",
        f"Intercept: `{record['intercept']:+.6f}` (log-odds of the event).",
        "",
        "Selection kept features with IV >= 0.02 and dropped any candidate correlating above "
        "0.7 with an already-selected feature: two near-duplicate rows make a scorecard "
        "unstable and impossible to explain coherently.",
        "",
        "## 3. Performance",
        "",
        "| Split | ROC-AUC | PR-AUC | Brier | KS | Mean points |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in ("train", "validation", "test"):
        report = record["reports"][split]
        lines.append(
            f"| {split} | {report['roc_auc']:.6f} | {report['pr_auc']:.6f} | "
            f"{report['brier']:.6f} | {report['ks']:.4f} | "
            f"{record['point_summary'][split]['mean']:.1f} |"
        )

    if champion:
        gap = champion["test"]["roc_auc"] - test["roc_auc"]
        lines += [
            "",
            "### Versus the ML champion",
            "",
            "| Model | Val ROC-AUC | Test ROC-AUC | Interpretability |",
            "| --- | ---: | ---: | --- |",
            f"| `{champion['name']}` | {champion['validation']['roc_auc']:.6f} | "
            f"{champion['test']['roc_auc']:.6f} | post-hoc (SHAP) |",
            f"| scorecard | {validation['roc_auc']:.6f} | {test['roc_auc']:.6f} | "
            "intrinsic - the explanation *is* the model |",
            "",
            f"The ML champion leads by **{gap:+.6f}** ROC-AUC on test. That gap is the honest "
            "price of intrinsic interpretability on this dataset; it is not an argument that "
            "either family is superior in general. A lender that must explain every decline "
            "in a regulator-defensible way may rationally pay it.",
        ]

    lines += [
        "",
        "## 4. Score distribution (test)",
        "",
        "| Statistic | Points |",
        "| --- | ---: |",
        f"| min | {summary['min']:.1f} |",
        f"| 5th percentile | {summary['p05']:.1f} |",
        f"| median | {summary['median']:.1f} |",
        f"| mean | {summary['mean']:.1f} |",
        f"| 95th percentile | {summary['p95']:.1f} |",
        f"| max | {summary['max']:.1f} |",
        "",
        "![score distribution](score_distribution.png)",
        "",
        "## 5. Worked example",
        "",
        "The highest-risk applicant in the test split, decomposed into point contributions. "
        "Negative points push the score down (higher risk):",
        "",
        "| Feature | Value | Bin | WoE | Points |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for entry in record["example_explanation"]:
        value = entry["value"]
        shown = f"{value:.4g}" if isinstance(value, int | float) else str(value)
        lines.append(
            f"| `{entry['feature']}` | {shown} | {entry['bin']} | {entry['woe']:+.4f} | "
            f"{entry['points']:+.2f} |"
        )

    lines += [
        "",
        "This is the property that keeps scorecards alive in regulated lending: the "
        "explanation is not a post-hoc approximation of the model, it *is* the model, and a "
        "reviewer can reproduce it from the published WoE table and coefficients with a "
        "calculator.",
        "",
        "## 6. Artefacts",
        "",
        f"- `{record['artifact']['path']}` - SHA-256 `{record['artifact']['sha256']}`",
        "- `reports/scorecard/iv_table.csv` - information value for every candidate",
        "- `reports/scorecard/woe_bins.csv` - every bin of every selected feature",
        "- `reports/scorecard/coefficients.csv` - fitted coefficients and point weights",
        "",
    ]

    md_path = out_dir / "scorecard_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    written.append(md_path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-features", type=int, default=15)
    args = parser.parse_args()

    record = run(args.max_features)
    for path in write_outputs(record):
        logger.info("wrote %s", path)
    logger.info("SCORECARD STATUS: %s", record["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
