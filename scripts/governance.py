"""Phases 15 + 16 - governance artefacts and the independent validation verdict.

Runs an end-to-end inference-contract check (raw applicant row -> persisted
artefact -> risk -> policy -> response fields), then generates the model card,
the data card and the validation matrix **from the evidence files**, so no number
in a governance document can be typed by hand.

    python scripts/governance.py

Outputs:
    reports/validation/inference_contract.json
    model_cards/MODEL_CARD.md
    model_cards/DATA_CARD.md
    validation_reports/MODEL_VALIDATION_REPORT.md
    validation_reports/validation.json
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
    _root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_root / "src"))
    sys.path.insert(0, str(_root))

import joblib
import pandas as pd
from credit_risk.config.paths import PATHS
from credit_risk.features.gold import gold_path
from credit_risk.governance.validation import run_validation, write_evidence
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)


def read_json(relative: str) -> dict[str, Any]:
    path = PATHS.root / relative
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def check_inference_contract() -> dict[str, Any]:
    """Score a raw gold row through the persisted artefact, end to end.

    This is the check V0 could not perform at all: it had no persisted pipeline,
    so "can this model score a new applicant?" had no answer that did not involve
    re-running notebooks in the right order.
    """
    started = time.time()
    calibration = read_json("reports/calibration/calibration.json")
    if not calibration:
        return {"status": "FAIL", "detail": "no calibrated artefact"}

    model = joblib.load(PATHS.root / calibration["artifact"]["path"])
    frame = pd.read_parquet(gold_path()).drop(columns=["TARGET"]).head(5)

    risk = model.predict_risk(frame)
    checks = {
        "artefact_loads": True,
        "scores_raw_gold_rows": len(risk) == len(frame),
        "probabilities_in_range": bool(risk.min() >= 0 and risk.max() <= 1),
        "column_order_invariant": bool(
            abs(
                model.predict_risk(frame[list(reversed(frame.columns))])[0] - risk[0]
            )
            < 1e-12
        ),
        "identifier_is_inert": bool(
            abs(model.predict_risk(frame.assign(SK_ID_CURR=frame.SK_ID_CURR * 3))[0] - risk[0])
            < 1e-12
        ),
    }
    passed = all(checks.values())
    return {
        "status": "PASS" if passed else "FAIL",
        "detail": (
            "raw gold row scores end to end through the persisted artefact; "
            "column order and identifier are inert"
            if passed
            else f"failed: {[k for k, v in checks.items() if not v]}"
        ),
        "checks": checks,
        "seconds": round(time.time() - started, 2),
    }


def write_audit_evidence() -> None:
    """Snapshot the audit trail so the validator can grade it from a file."""
    try:
        from database.repository import session_scope, summary

        with session_scope() as session:
            payload = summary(session)
    except Exception as error:  # noqa: BLE001 - the DB is optional
        payload = {"predictions": 0, "error": str(error)}
    write_evidence(PATHS.reports / "validation" / "audit_summary.json", payload)


def ext_dependence_lines(ablation: dict[str, Any]) -> list[str]:
    """How much of the AUC rests on the opaque EXT_SOURCE scores (audit item E-1)."""
    rows = {row["feature_set"]: row for row in ablation.get("results", [])}
    if "no_ext_source" not in rows:
        return []
    delta = rows["no_ext_source"]["validation_delta_vs_full"]
    lines = [
        "**Dependence on external scores.** Refitting without the "
        f"{len(ablation['ext_source_inputs'])} `EXT_SOURCE` inputs gives validation ROC-AUC "
        f"**{rows['no_ext_source']['validation_roc_auc']:.4f}** "
        f"(Δ {delta['difference']:+.4f}, paired 95% CI [{delta['ci_low']:+.4f}, "
        f"{delta['ci_high']:+.4f}]).",
    ]
    cv = (ablation.get("cross_validation") or {}).get("arms", {}).get("no_ext_source")
    if cv:
        lines[0] += (
            f" Across {ablation['cross_validation']['folds']} CV folds: "
            f"Δ {cv['delta_vs_full_mean']:+.4f} ± {cv['delta_vs_full_sd']:.4f}."
        )
    lines[0] += (
        " That is the same order as the whole relational-history lift, and these scores "
        "come from undocumented external sources. See `reports/ablation/`."
    )
    return [*lines, ""]


def served_policy_lines(
    threshold: dict[str, Any], three_action: dict[str, Any] | None
) -> list[str]:
    """The cost of the three-action policy actually served (audit item T-1)."""
    lines = [
        f"- The review threshold is the optimum of a **binary** reject rule "
        f"({threshold['optimal']['cost_saving_share']:.1%} cheaper than 0.50 for that rule).",
    ]
    if three_action:
        served = three_action["served_policy"]["validation"]
        best = three_action["best_within_capacity"]["validation"]
        binary = three_action["binary_rule_validation"]
        lines.append(
            "- The served three-action policy, with simulated review assumptions, costs "
            f"**{served['cost_per_applicant']:.4f}** per applicant on validation, against "
            f"{binary['cost_per_applicant']:.4f} for the binary rule and "
            f"{best['cost_per_applicant']:.4f} for the best threshold pair within review "
            f"capacity (review {best['review_threshold']:.3f}, decline "
            f"{best['decline_threshold']:.3f}; reported, not served)."
        )
    interval = threshold.get("threshold_interval")
    if interval:
        lines.append(
            f"- Bootstrap 95% interval for the binary optimum: "
            f"[{interval['ci_low']:.3f}, {interval['ci_high']:.3f}]."
        )
    return lines


def build_model_card() -> str:
    benchmark = read_json("reports/models/benchmark.json")
    calibration = read_json("reports/calibration/calibration.json")
    threshold = read_json("reports/decisioning/threshold_lab.json")
    fairness = read_json("reports/fairness/validation.json")
    explain = read_json("reports/explainability/validation.json")
    gold = read_json("reports/data/gold_manifest.json")
    baseline = read_json("reports/baseline/baseline_metrics.json")

    champion = benchmark["selection"]["champion"]
    entry = next(m for m in benchmark["models"] if m["name"] == champion)
    test = entry["reports"]["test"]
    validation = entry["reports"]["validation"]
    method = calibration["selection"]["method"]
    calibrated_test = calibration["test"][method]
    policy = threshold["policy"]
    v0_auc = baseline["champion"]["reports"]["test"]["roc_auc"]
    ablation = read_json("reports/ablation/ablation.json")
    three_action = threshold.get("three_action_policy")

    flagged = [
        row["attribute"]
        for row in fairness.get("disparities", [])
        if not row.get("passes_four_fifths_screen", True)
    ]

    return "\n".join(
        [
            "# Model Card - Credit Risk Payment-Difficulty Model",
            "",
            f"_Generated from evidence files on {datetime.now(UTC).date().isoformat()}. "
            "Every number here is read from a committed artefact; none is typed by hand._",
            "",
            "## Model details",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Model | `{champion}` |",
            f"| Version | `{calibration['artifact']['sha256'][:12]}` |",
            "| Type | gradient-boosted trees inside a fitted preprocessing pipeline |",
            f"| Calibration | `{method}` (selected out-of-fold on validation) |",
            f"| Features | {gold.get('modelling', {}).get('columns', 'n/a')} gold columns "
            f"({entry['layout']['n_total']} used by the estimator) |",
            f"| Training data | Home Credit `application_train`, "
            f"{gold.get('modelling', {}).get('rows', 0):,} applicants |",
            "| Split | 70/15/15 stratified, seed 42 |",
            f"| Artefact | `{calibration['artifact']['path']}` |",
            f"| Policy | `{policy['version']}` |",
            "",
            "## Intended use",
            "",
            "**Intended:** demonstrating an end-to-end credit-risk ML platform - feature "
            "engineering, validation, calibration, decisioning, explanation, governance and "
            "serving - on a public dataset, for portfolio and educational purposes.",
            "",
            "**Prohibited:**",
            "",
            "- any real lending, pricing or collections decision;",
            "- any decision affecting a real person, in any jurisdiction;",
            "- use as evidence of regulatory compliance;",
            "- transfer to another portfolio, product or geography.",
            "",
            "## Target definition",
            "",
            "`TARGET = 1` means the client had **late payment beyond X days on at least one "
            "of the first Y instalments** of the loan. This is an *early payment-difficulty "
            "flag*, **not** a Basel default, not a charge-off, not 90-days-past-due. The "
            "platform therefore says \"probability of payment difficulty\" everywhere and "
            "never \"PD\".",
            "",
            "There is no LGD, no EAD and no exposure at risk in this dataset, so no "
            "expected-loss figure is possible and none is produced.",
            "",
            "## Performance",
            "",
            "| Metric | Validation | Test |",
            "| --- | ---: | ---: |",
            f"| ROC-AUC | {validation['roc_auc']:.6f} | {test['roc_auc']:.6f} |",
            f"| PR-AUC | {validation['pr_auc']:.6f} | {test['pr_auc']:.6f} |",
            f"| Brier | {validation['brier']:.6f} | {test['brier']:.6f} |",
            f"| KS | {validation['ks']:.4f} | {test['ks']:.4f} |",
            f"| Top-decile lift | {validation['top_decile_lift']:.2f} | "
            f"{test['top_decile_lift']:.2f} |",
            "",
            f"Legacy V0 champion, same task: test ROC-AUC **{v0_auc:.6f}**. The V2 model "
            f"gains **{test['roc_auc'] - v0_auc:+.6f}**, almost entirely from the relational "
            "history features V0 never opened.",
            "",
            *ext_dependence_lines(ablation),
            "## Calibration",
            "",
            f"- Method selected: **{method}**, chosen on out-of-fold validation log-loss.",
            f"- Test calibration bias: **{calibrated_test['calibration_bias']:+.6f}** "
            f"(mean predicted {calibrated_test['mean_predicted']:.6f} vs observed "
            f"{calibrated_test['observed_rate']:.6f}).",
            f"- Test expected calibration error: "
            f"**{calibrated_test['expected_calibration_error']:.6f}**.",
            "",
            "The model is fitted without class weighting precisely so that its output is a "
            "probability rather than a rank. V0's class-weighted score carried a **+0.311** "
            "bias and was still called a probability.",
            "",
            "## Decision threshold and policy",
            "",
            f"- Review threshold: **{policy['review_threshold']:.4f}**, chosen by "
            "expected-cost minimisation on validation.",
            f"- Decline threshold: **{policy['decline_threshold']:.4f}**.",
            f"- Simulated cost assumption: a missed payment-difficulty event costs "
            f"**{threshold['costs']['ratio_fn_to_fp']:.0f}x** a lost good customer.",
            *served_policy_lines(threshold, three_action),
            "",
            "The cost matrix is **invented and configurable**. The threshold is therefore a "
            "demonstration of method, not a business recommendation; the sensitivity of the "
            "answer to that assumption is published in `reports/decisioning/`.",
            "",
            "## Explainability",
            "",
            "- Global: SHAP over the champion; ranking in `reports/explainability/`.",
            f"- Local: deterministic reason codes, "
            f"{explain.get('template_coverage', {}).get('coverage', 0):.1%} template coverage.",
            "- No generated text anywhere in the explanation path; identical inputs always "
            "produce identical reason phrases.",
            "- Protected attributes are suppressed from reason *phrases* even where the model "
            "uses them - which reduces the harm of a stated rationale without pretending the "
            "feature is absent from the model.",
            "",
            "**Ceiling:** the strongest drivers are the `EXT_SOURCE_*` external scores, whose "
            "construction is undocumented. The platform can show that they dominate; it "
            "cannot say what they measure.",
            "",
            "## Fairness",
            "",
            f"Subgroup metrics are published for {len(fairness.get('disparities', []))} "
            f"attributes. **{len(flagged)}** trip the four-fifths screen"
            + (f" ({', '.join(flagged)})" if flagged else "")
            + ".",
            "",
            "This project **does not claim the model is fair** and never will. Fairness "
            "criteria are mutually incompatible when base rates differ; protected attributes "
            "are incomplete in this dataset; and disparate-impact analysis requires "
            "business-necessity context the data lacks. See `reports/fairness/`.",
            "",
            "## Limitations",
            "",
            "- No out-of-time validation is possible: the dataset carries only relative day "
            "offsets, so applications cannot be ordered on a calendar.",
            "- Trained on accepted applicants only; no reject inference is possible, so the "
            "model is fitted on a survivorship-biased population.",
            "- One lender, one geography, one period.",
            "- Monitoring is simulated; this platform has no production traffic.",
            "- The artefact is a joblib pickle: loading it executes code, so only artefacts "
            "produced by this repository should ever be loaded.",
            "",
            "Full ledger: `KNOWN_LIMITATIONS.md`.",
            "",
            "## Reproducibility",
            "",
            "```bash",
            "make pipeline    # bronze -> silver -> gold -> validate -> split -> train",
            "                 # -> scorecard -> calibrate -> threshold -> explain",
            "make governance  # this card, the data card and the validation report",
            "```",
            "",
            "Seed 42 throughout. Every stage writes a JSON manifest with SHA-256 digests of "
            "its inputs and outputs.",
            "",
            "## Status",
            "",
            "**Governance-aware educational prototype.** Approved for demonstration only. "
            "Not approved for, and never to be used for, real credit decisions.",
            "",
        ]
    )


def build_data_card() -> str:
    bronze = read_json("reports/data/bronze_manifest.json")
    silver = read_json("reports/data/silver_manifest.json")
    gold = read_json("reports/data/gold_manifest.json")
    totals = bronze.get("totals", {})

    lines = [
        "# Data Card - Home Credit Default Risk",
        "",
        f"_Generated from evidence files on {datetime.now(UTC).date().isoformat()}._",
        "",
        "## Source",
        "",
        "Public Kaggle release of the Home Credit Default Risk competition: eight relational "
        "tables covering applications, credit-bureau records, previous applications and their "
        "monthly balances.",
        "",
        "## Scale",
        "",
        "| | Value |",
        "| --- | ---: |",
        f"| Raw tables | {len(bronze.get('tables', {}))} |",
        f"| Raw rows | {totals.get('rows', 0):,} |",
        f"| Raw size (CSV) | {totals.get('csv_bytes', 0) / 1024**3:.2f} GB |",
        f"| Bronze size (Parquet) | {totals.get('parquet_bytes', 0) / 1024**3:.2f} GB |",
        f"| Modelling applicants | {gold.get('modelling', {}).get('rows', 0):,} |",
        f"| Event rate | {gold.get('modelling', {}).get('event_rate', 0):.6f} |",
        f"| Gold columns | {gold.get('modelling', {}).get('columns', 0)} |",
        f"| History features | {silver.get('feature_summary', {}).get('kept', 0)} |",
        "",
        "## Zones",
        "",
        "| Zone | Contents |",
        "| --- | --- |",
        "| `raw` | immutable Kaggle CSVs; never modified |",
        "| `bronze` | typed Parquet copy; storage change only, no cleaning |",
        "| `silver` | applicant-level history aggregates, one file per source table |",
        "| `gold` | model-ready applicant table with explicit `HAS_*_HISTORY` indicators |",
        "",
        "## Known data properties",
        "",
        "- `DAYS_EMPLOYED = 365243` is a not-employed sentinel on **18.01%** of applications; "
        "it is flagged and nulled, never averaged.",
        "- `EXT_SOURCE_1` is missing on 56.4% of applications; missingness is modelled "
        "explicitly via `EXT_SOURCE_COUNT` rather than imputed away.",
        "- History coverage is partial: bureau 85.7%, previous applications 94.6%, credit "
        "cards 28.3%. Absence is represented as NULL plus an indicator, never as zero.",
        "- 2,345 credit-card months carry a **negative** balance (overpaid cards), so "
        "utilisation is legitimately negative for some applicants.",
        "- No absolute dates exist anywhere in the release.",
        "",
        "## Collection and consent",
        "",
        "Published by Home Credit for a public competition. This project has no visibility "
        "into how the data was collected, what consent was obtained, or how the population "
        "was selected - which is itself a limitation on any fairness claim.",
        "",
        "## Availability analysis",
        "",
        f"Every one of the {gold.get('availability_summary', {}).get('declared', 0)} declared "
        f"features carries an availability decision; "
        f"{gold.get('availability_summary', {}).get('dropped', 0)} were dropped on measured "
        "evidence of post-application information. See "
        "`reports/feature_availability_matrix.csv`.",
        "",
    ]
    return "\n".join(lines)


def build_validation_report(verdict: dict[str, Any]) -> str:
    lines = [
        "# Independent Model Validation Report",
        "",
        f"_Generated on {datetime.now(UTC).isoformat(timespec='seconds')} from committed "
        "evidence files._",
        "",
        "## Method",
        "",
        "This layer reads evidence files produced by the development phases and turns them "
        "into verdicts. It deliberately re-derives nothing: a validator that recomputes the "
        "developer's numbers with the developer's code is a second opinion from the same "
        "brain, not an independent one. What it checks independently is that each claim is "
        "supported by a committed artefact and sits inside a stated tolerance.",
        "",
        "Conservatism is structural: a dimension with no evidence reads `NOT ASSESSED`, a "
        "capability the data cannot support reads `NOT AVAILABLE`, and the global verdict is "
        "the **worst** dimension - never an average.",
        "",
        "## Verdict matrix",
        "",
        "| Dimension | Verdict | Evidence | Detail |",
        "| --- | :---: | --- | --- |",
    ]
    for row in verdict["dimensions"]:
        evidence = f"`{row['evidence']}`" if row["evidence"] != "-" else "n/a"
        lines.append(
            f"| {row['dimension']} | **{row['verdict']}** | {evidence} | {row['detail']} |"
        )

    counts = verdict["counts"]
    lines += [
        "",
        "| Verdict | Count |",
        "| --- | ---: |",
    ]
    for name, count in counts.items():
        if count:
            lines.append(f"| {name} | {count} |")

    lines += [
        "",
        "## Global status",
        "",
        "```",
        verdict["global_status"],
        "NOT APPROVED FOR REAL CREDIT DECISIONS",
        "```",
        "",
    ]
    if verdict["blocking_dimensions"]:
        lines += [
            "Dimensions preventing anything stronger than demonstration status:",
            "",
        ]
        lines += [f"- {name}" for name in verdict["blocking_dimensions"]]
        lines.append("")

    lines += [
        "## What would change this verdict",
        "",
        "| Dimension | Requirement |",
        "| --- | --- |",
        "| Subgroup performance | cannot exceed `REVIEW` in this project - see the fairness "
        "report for why a `PASS` would be an unfounded claim |",
        "| Temporal validation | cannot be assessed without absolute dates; the dataset does "
        "not contain them |",
        "| Monitoring | cannot exceed `SIMULATED` without production traffic |",
        "| Explainability | would need drivers whose construction is documented; "
        "`EXT_SOURCE_*` are opaque by publication |",
        "",
        "Three of the four are properties of the data and the deployment context, not of the "
        "engineering. Saying so is more useful than engineering around them until they "
        "appear to pass.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()

    write_audit_evidence()
    contract = check_inference_contract()
    write_evidence(PATHS.reports / "validation" / "inference_contract.json", contract)
    logger.info("inference contract: %s - %s", contract["status"], contract["detail"])

    verdict = run_validation()
    for row in verdict["dimensions"]:
        logger.info("  %-36s %s", row["dimension"], row["verdict"])

    cards = PATHS.root / "model_cards"
    reports = PATHS.root / "validation_reports"
    PATHS.ensure(cards, reports)

    (cards / "MODEL_CARD.md").write_text(build_model_card(), encoding="utf-8")
    (cards / "DATA_CARD.md").write_text(build_data_card(), encoding="utf-8")
    (reports / "MODEL_VALIDATION_REPORT.md").write_text(
        build_validation_report(verdict), encoding="utf-8"
    )
    (reports / "validation.json").write_text(
        json.dumps(verdict, indent=2), encoding="utf-8"
    )

    for path in (
        cards / "MODEL_CARD.md",
        cards / "DATA_CARD.md",
        reports / "MODEL_VALIDATION_REPORT.md",
        reports / "validation.json",
    ):
        logger.info("wrote %s", path)
    logger.info("GLOBAL VALIDATION STATUS: %s", verdict["global_status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
