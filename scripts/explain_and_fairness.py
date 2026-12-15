"""Phases 12 + 14 - global/local explanation and subgroup analysis.

Runs SHAP over the champion on a sample of the test split, publishes the global
ranking and worked local explanations with deterministic reason codes, then
measures subgroup behaviour under the frozen policy threshold.

    python scripts/explain_and_fairness.py
    python scripts/explain_and_fairness.py --sample 3000

Outputs:
    reports/explainability/{global_importance.csv,global_importance_full.csv,
                            importance_groups.csv,shap_summary.png,examples.json,report.md}
    reports/fairness/{subgroup_metrics.csv,disparity_summary.csv,fairness_report.md}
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
from credit_risk.explainability.groups import group_importance  # noqa: E402
from credit_risk.explainability.reasons import (  # noqa: E402
    SUPPRESSED_FROM_REASONS,
    template_coverage,
)
from credit_risk.explainability.shap_explainer import build_explainer  # noqa: E402
from credit_risk.fairness.subgroups import (  # noqa: E402
    DISCLAIMER,
    MIN_RELIABLE_GROUP,
    SUBGROUPS,
    disparity_summary,
    subgroup_metrics,
)
from credit_risk.features.gold import gold_path  # noqa: E402
from credit_risk.pipelines.splits import load_splits, split_frames  # noqa: E402
from credit_risk.utils.logging import get_logger  # noqa: E402
from credit_risk.utils.seed import set_global_seed  # noqa: E402

logger = get_logger(__name__)


def load_artifacts() -> tuple[Any, float, str]:
    calibration = json.loads(
        (PATHS.reports / "calibration" / "calibration.json").read_text(encoding="utf-8")
    )
    model = joblib.load(PATHS.root / calibration["artifact"]["path"])
    policy_file = json.loads(
        (PATHS.reports / "decisioning" / "threshold_lab.json").read_text(encoding="utf-8")
    )
    return model, float(policy_file["policy"]["review_threshold"]), calibration["model"]


def run(sample: int) -> dict[str, Any]:
    started = time.time()
    config = load_experiment_config()
    set_global_seed(config.random_seed)

    model, threshold, model_name = load_artifacts()
    gold = pd.read_parquet(gold_path())
    frames = split_frames(gold, load_splits())
    X_test, y_test = frames["test"]

    risk = model.predict_risk(X_test)

    rng = np.random.default_rng(config.random_seed)
    index = rng.choice(len(X_test), size=min(sample, len(X_test)), replace=False)
    X_sample = X_test.iloc[index].reset_index(drop=True)
    logger.info("explaining %s applicants with SHAP", len(X_sample))

    explainer = build_explainer(model.pipeline, X_sample.head(200))
    importance_full = explainer.global_importance(
        X_sample, top_n=len(explainer.feature_names)
    )
    importance = importance_full.head(30)
    shap_matrix = explainer.shap_values(X_sample)

    sample_risk = model.predict_risk(X_sample)
    examples = {
        label: explainer.explain_row(X_sample, int(position))
        for label, position in (
            ("highest_risk", int(np.argmax(sample_risk))),
            ("lowest_risk", int(np.argmin(sample_risk))),
            ("median_risk", int(np.argsort(sample_risk)[len(sample_risk) // 2])),
        )
    }
    for label, payload in examples.items():
        payload["calibrated_risk"] = float(sample_risk[
            {
                "highest_risk": int(np.argmax(sample_risk)),
                "lowest_risk": int(np.argmin(sample_risk)),
                "median_risk": int(np.argsort(sample_risk)[len(sample_risk) // 2]),
            }[label]
        ])

    # Determinism check: the same applicant must always yield the same codes.
    repeat = explainer.explain_row(X_sample, int(np.argmax(sample_risk)))
    deterministic = [c["reason"] for c in repeat["risk_increasing"]] == [
        c["reason"] for c in examples["highest_risk"]["risk_increasing"]
    ]

    logger.info("subgroup analysis at threshold %.4f", threshold)
    metrics = subgroup_metrics(X_test, y_test, risk, threshold)
    disparities = disparity_summary(metrics)
    for _, row in disparities.iterrows():
        logger.info(
            "  %-14s flag-rate gap=%.4f four-fifths=%.3f (%s)",
            row["attribute"],
            row["flag_rate_gap"],
            row["four_fifths_ratio"],
            "screen passed" if row["passes_four_fifths_screen"] else "SCREEN FLAGGED",
        )

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - started, 1),
        "model": model_name,
        "threshold": threshold,
        "sample_size": int(len(X_sample)),
        "importance": importance.to_dict(orient="records"),
        "importance_full": importance_full,
        "importance_groups": group_importance(importance_full),
        "examples": examples,
        "deterministic_reason_codes": deterministic,
        "template_coverage": template_coverage(
            explainer.feature_names,
            dict(zip(importance["feature"], importance["mean_abs_shap"], strict=True)),
        ),
        "subgroup_metrics": metrics,
        "disparities": disparities,
        "shap_matrix": shap_matrix,
        "shap_features": explainer.feature_names,
        "status": "PASS" if deterministic else "FAIL",
    }


def write_explainability(record: dict[str, Any]) -> list[Path]:
    out_dir = PATHS.reports / "explainability"
    PATHS.ensure(out_dir)
    written: list[Path] = []

    importance = pd.DataFrame(record["importance"])
    path = out_dir / "global_importance.csv"
    importance.to_csv(path, index=False)
    written.append(path)

    full_path = out_dir / "global_importance_full.csv"
    record["importance_full"].to_csv(full_path, index=False)
    written.append(full_path)

    groups: pd.DataFrame = record["importance_groups"]
    groups_path = out_dir / "importance_groups.csv"
    groups.to_csv(groups_path, index=False)
    written.append(groups_path)

    top = importance.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(top["feature"], top["mean_abs_shap"], color="steelblue")
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title(f"Global feature importance - {record['model']}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    png = out_dir / "shap_summary.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(png)

    examples_path = out_dir / "examples.json"
    examples_path.write_text(
        json.dumps(record["examples"], indent=2, default=str), encoding="utf-8"
    )
    written.append(examples_path)

    coverage = record["template_coverage"]
    lines: list[str] = [
        "# Explainability",
        "",
        f"Generated: `{record['generated_at']}` | model: `{record['model']}` | "
        f"SHAP sample: {record['sample_size']:,} test applicants",
        "",
        "Regenerate with `python scripts/explain_and_fairness.py` (or `make explain`).",
        "",
        "## 1. How reason codes are produced",
        "",
        "Every phrase is a **template attached to a feature**, selected by the sign of that "
        "applicant's own SHAP contribution. Nothing is generated: no language model is "
        "involved anywhere in this path. A feature without a template produces a mechanical "
        "sentence naming the feature rather than an invented rationale.",
        "",
        f"- Template coverage: **{coverage['with_template']} of {coverage['features']}** "
        f"model features ({coverage['coverage']:.1%}).",
        f"- Cumulative mean absolute SHAP importance covered by templates: "
        f"**{coverage['importance_coverage']:.1%}** (target: 90%).",
        f"- Determinism check (same applicant scored twice yields identical codes): "
        f"**{'PASS' if record['deterministic_reason_codes'] else 'FAIL'}**.",
        "- Attributes suppressed from *reasons* even when the model uses them: "
        + ", ".join(f"`{name}`" for name in sorted(SUPPRESSED_FROM_REASONS))
        + ". Naming these in a decline rationale is a legal and ethical problem "
        "regardless of their statistical contribution; suppressing the phrase does not "
        "remove the feature from the model, and that distinction is deliberate and "
        "recorded in `KNOWN_LIMITATIONS.md`.",
        "",
        "## 2. Global importance",
        "",
        "| Rank | Feature | Mean \\|SHAP\\| | Mean SHAP |",
        "| ---: | --- | ---: | ---: |",
    ]
    for i, row in importance.head(20).iterrows():
        lines.append(
            f"| {i + 1} | `{row['feature']}` | {row['mean_abs_shap']:.6f} | "
            f"{row['mean_shap']:+.6f} |"
        )

    lines += [
        "",
        "![global importance](shap_summary.png)",
        "",
        "### Importance by data source",
        "",
        f"Mean \\|SHAP\\| summed over **all {len(record['importance_full'])}** model inputs "
        "(`global_importance_full.csv`), grouped by where each input comes from "
        "(`importance_groups.csv`).",
        "",
        "| Source | Inputs | Mean \\|SHAP\\| | Share |",
        "| --- | ---: | ---: | ---: |",
    ]
    for _, row in groups.iterrows():
        lines.append(
            f"| {row['group']} | {row['features']} | {row['mean_abs_shap']:.4f} | "
            f"{row['share']:.1%} |"
        )

    lines += [
        "",
        "## 3. Worked local explanations",
        "",
    ]
    titles = {
        "highest_risk": "Highest-risk applicant in the sample",
        "median_risk": "Median-risk applicant",
        "lowest_risk": "Lowest-risk applicant",
    }
    for key, title in titles.items():
        example = record["examples"][key]
        lines += [
            f"### {title}",
            "",
            f"Calibrated probability of payment difficulty: "
            f"**{example['calibrated_risk']:.4f}**",
            "",
            "| Direction | Reason | Feature | SHAP |",
            "| --- | --- | --- | ---: |",
        ]
        for entry in example["risk_increasing"]:
            lines.append(
                f"| raises | {entry['reason']} | `{entry['feature']}` | "
                f"{entry['contribution']:+.4f} |"
            )
        for entry in example["risk_reducing"]:
            lines.append(
                f"| lowers | {entry['reason']} | `{entry['feature']}` | "
                f"{entry['contribution']:+.4f} |"
            )
        lines.append("")

    lines += [
        "## 4. Limitations",
        "",
        "- SHAP explains the **raw** model output. The calibrator on top is monotonic, so "
        "the contributions explain the ranking exactly and the probability monotonically, "
        "but they do not decompose the calibrated probability additively.",
        "- SHAP values are attributions, **not causal effects**. \"Reducing this feature "
        "would lower the risk by X\" does not follow from anything on this page.",
        "- The strongest drivers are the `EXT_SOURCE_*` scores, whose construction is "
        "undocumented. The platform can say *that* they dominate; it cannot say what they "
        "measure. That is a real explainability ceiling, not a presentation problem.",
        "",
    ]
    report = out_dir / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    written.append(report)
    return written


def write_fairness(record: dict[str, Any]) -> list[Path]:
    out_dir = PATHS.reports / "fairness"
    PATHS.ensure(out_dir)
    written: list[Path] = []

    metrics: pd.DataFrame = record["subgroup_metrics"]
    disparities: pd.DataFrame = record["disparities"]

    metrics_path = out_dir / "subgroup_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    written.append(metrics_path)

    disparity_path = out_dir / "disparity_summary.csv"
    disparities.to_csv(disparity_path, index=False)
    written.append(disparity_path)

    flagged = disparities[~disparities["passes_four_fifths_screen"]]
    lines: list[str] = [
        "# Subgroup (Fairness) Analysis",
        "",
        f"Generated: `{record['generated_at']}` | model: `{record['model']}` | "
        f"policy threshold: `{record['threshold']:.4f}` | split: test",
        "",
        f"> **{DISCLAIMER}**",
        "",
        "Regenerate with `python scripts/explain_and_fairness.py` (or `make explain`).",
        "",
        "## 1. What this is and is not",
        "",
        "This page **measures** how the model and the simulated policy behave across groups. "
        "It does not conclude that the model is fair, and no artefact of this project will "
        "ever say so, for three reasons:",
        "",
        "1. The dataset carries an incomplete, jurisdiction-specific set of protected "
        "attributes - ethnicity, disability and many others are simply absent.",
        "2. Fairness criteria are **mathematically incompatible** in general: when base "
        "rates differ across groups, a model cannot satisfy equalised odds and calibration "
        "at the same time. Any single passing metric is therefore a choice of criterion, "
        "not a verdict.",
        "3. Disparate-impact analysis requires business-necessity context this data lacks.",
        "",
        f"Groups smaller than {MIN_RELIABLE_GROUP:,} rows are reported but marked unreliable; "
        "a subgroup AUC computed on a few dozen applicants is noise.",
        "",
        "## 2. Disparity summary",
        "",
        "| Attribute | Groups | Flag-rate min | max | gap | Four-fifths ratio | Screen |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for _, row in disparities.iterrows():
        screen = "pass" if row["passes_four_fifths_screen"] else "**FLAGGED**"
        lines.append(
            f"| {row['attribute']} | {row['groups_compared']} | {row['flag_rate_min']:.4f} | "
            f"{row['flag_rate_max']:.4f} | {row['flag_rate_gap']:.4f} | "
            f"{row['four_fifths_ratio']:.3f} | {screen} |"
        )

    lines += [
        "",
        "The **four-fifths ratio** is the least-flagged group's rate divided by the "
        "most-flagged group's. A value below 0.8 is the conventional screening trigger in "
        "US employment law. It is reported here as a *screen*, not a finding: whether it "
        "applies to credit in a given jurisdiction is a legal question, and a flagged "
        "screen is a prompt to investigate, not proof of discrimination.",
        "",
    ]
    if len(flagged):
        lines += [
            "### Attributes that trip the screen",
            "",
        ]
        for _, row in flagged.iterrows():
            lines.append(
                f"- **{row['attribute']}**: flag rates range {row['flag_rate_min']:.1%} to "
                f"{row['flag_rate_max']:.1%} (ratio {row['four_fifths_ratio']:.3f}); "
                f"underlying event rates differ by {row['event_rate_gap']:.1%}, "
                f"TPR gap {row['tpr_gap']:.3f}, FPR gap {row['fpr_gap']:.3f}."
            )
        lines += [
            "",
            "A flag-rate gap is not automatically discrimination: where the observed event "
            "rate also differs, a calibrated model *will* flag the higher-risk group more "
            "often. The event-rate column is included precisely so that the two are not "
            "confused - and neither is a defence on its own.",
            "",
        ]

    lines += [
        "## 3. Group detail",
        "",
        "| Attribute | Group | n | Event rate | Mean risk | Flag rate | ROC-AUC | "
        "Calib. bias | TPR | FPR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in metrics.iterrows():
        def fmt(value: Any) -> str:
            return "n/a" if pd.isna(value) else f"{value:.4f}"

        marker = "" if row["reliable"] else " ⚠"
        lines.append(
            f"| {row['attribute']} | {row['group']}{marker} | {row['n']:,} | "
            f"{row['event_rate']:.4f} | {row['mean_predicted_risk']:.4f} | "
            f"{row['flag_rate']:.4f} | {fmt(row['roc_auc'])} | "
            f"{fmt(row['calibration_bias'])} | {fmt(row['tpr'])} | {fmt(row['fpr'])} |"
        )

    lines += [
        "",
        "⚠ = fewer than "
        f"{MIN_RELIABLE_GROUP:,} rows or single-class; metrics omitted as unreliable.",
        "",
        "## 4. Attributes analysed",
        "",
        "| Attribute | Source column | Why it is here |",
        "| --- | --- | --- |",
    ]
    for definition in SUBGROUPS:
        lines.append(f"| {definition.name} | `{definition.column}` | {definition.note} |")

    lines += [
        "",
        "## 5. Verdict",
        "",
        "`REVIEW`. Measurable disparities exist and are published above. This project does "
        "not have the data, the jurisdiction-specific legal framework, or the "
        "business-necessity context required to turn those measurements into a compliance "
        "conclusion - and manufacturing one would be exactly the kind of unfounded claim "
        "this platform exists to avoid.",
        "",
    ]
    report = out_dir / "fairness_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    written.append(report)
    return written


def write_validation_evidence(record: dict[str, Any]) -> list[Path]:
    """Small machine-readable files for the independent validator (Phase 16)."""
    from credit_risk.governance.validation import write_evidence

    explain_path = PATHS.reports / "explainability" / "validation.json"
    write_evidence(
        explain_path,
        {
            "deterministic_reason_codes": record["deterministic_reason_codes"],
            "template_coverage": record["template_coverage"],
            "model": record["model"],
        },
    )
    fairness_path = PATHS.reports / "fairness" / "validation.json"
    write_evidence(
        fairness_path,
        {
            "threshold": record["threshold"],
            "disparities": record["disparities"].to_dict(orient="records"),
        },
    )
    return [explain_path, fairness_path]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=5000)
    args = parser.parse_args()

    record = run(args.sample)
    record.pop("shap_matrix", None)
    evidence = write_validation_evidence(record)
    for path in write_explainability(record) + write_fairness(record) + evidence:
        logger.info("wrote %s", path)
    logger.info("EXPLAIN/FAIRNESS STATUS: %s", record["status"])
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
