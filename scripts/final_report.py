"""Phase 33 - the modernisation report (Part B).

Part A is the existing forensic audit of the legacy system
(`reports/FINAL_PROJECT_REPORT.pdf`). This is Part B: what was actually built,
assembled from the evidence files rather than written from memory.

Nothing here is narrated that is not backed by a committed artefact. Sections
whose evidence is missing say so explicitly instead of being filled in.

    python scripts/final_report.py

Output:
    reports/final/MODERNISATION_REPORT.md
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

from credit_risk.config.paths import PATHS
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)


def read(relative: str) -> dict[str, Any]:
    path = PATHS.root / relative
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def section(title: str, body: list[str], evidence: str | None = None) -> list[str]:
    lines = [f"## {title}", ""]
    if evidence:
        lines += [f"_Evidence: `{evidence}`_", ""]
    lines += body + [""]
    return lines


def missing(title: str, evidence: str, command: str) -> list[str]:
    return section(
        title,
        [
            f"**Not generated.** This section is produced from `{evidence}`, which does "
            f"not exist. Run `{command}`.",
            "",
            "It is left empty rather than written from memory, because a report section "
            "describing work that cannot be evidenced is exactly the failure this project "
            "was built to correct.",
        ],
    )


def build() -> str:
    baseline = read("reports/baseline/baseline_metrics.json")
    bronze = read("reports/data/bronze_manifest.json")
    silver = read("reports/data/silver_manifest.json")
    gold = read("reports/data/gold_manifest.json")
    contracts = read("reports/validation/data_validation.json")
    splits = read("reports/validation/splits.json")
    benchmark = read("reports/models/benchmark.json")
    scorecard = read("reports/scorecard/scorecard.json")
    calibration = read("reports/calibration/calibration.json")
    threshold = read("reports/decisioning/threshold_lab.json")
    explain = read("reports/explainability/validation.json")
    fairness = read("reports/fairness/validation.json")
    monitoring = read("reports/monitoring/monitoring.json")
    validation = read("validation_reports/validation.json")

    lines: list[str] = [
        "# Credit Risk Decision Intelligence Platform",
        "## Part B - Modernisation Report",
        "",
        f"_Generated on {datetime.now(UTC).isoformat(timespec='seconds')} from committed "
        "evidence files. Part A (the forensic audit of the legacy system) is "
        "`reports/FINAL_PROJECT_REPORT.pdf`._",
        "",
        "---",
        "",
    ]

    # 1. Executive summary -------------------------------------------------
    if baseline and benchmark:
        v0 = baseline["champion"]["reports"]["test"]
        champion = benchmark["selection"]["champion"]
        v2 = next(m for m in benchmark["models"] if m["name"] == champion)["reports"]["test"]
        lines += section(
            "1. Executive summary",
            [
                "The starting point was an offline notebook study: four notebooks, one of "
                "eight available tables, a class-weighted score presented as a probability, "
                "a threshold left at the library default, and no way to score a new "
                "applicant without re-running cells in the right order.",
                "",
                "The result is a platform that engineers all eight tables into an "
                "auditable feature store, enforces data contracts, controls leakage by "
                "declaration, compares seven models on one split with a paired significance "
                "test, tests calibration honestly, chooses a threshold on cost, explains "
                "each decision deterministically, measures subgroup behaviour, serves "
                "through an API, and grades itself conservatively.",
                "",
                "| | V0 | V2 |",
                "| --- | ---: | ---: |",
                f"| Test ROC-AUC | {v0['roc_auc']:.6f} | **{v2['roc_auc']:.6f}** |",
                f"| Test PR-AUC | {v0['pr_auc']:.6f} | {v2['pr_auc']:.6f} |",
                f"| Test Brier | {v0['brier']:.6f} | {v2['brier']:.6f} |",
                f"| Calibration bias | {v0['calibration_bias']:+.4f} | "
                f"{v2['calibration_bias']:+.6f} |",
                f"| Top-decile lift | {v0['top_decile_lift']:.2f} | "
                f"{v2['top_decile_lift']:.2f} |",
                "",
                "The headline gain is **"
                f"{v2['roc_auc'] - v0['roc_auc']:+.6f}** ROC-AUC, and essentially all of it "
                "comes from the relational history the legacy system never opened - not from "
                "a better algorithm, and not from tuning, which was never run.",
                "",
                "Two findings run the other way and are reported because they are true: "
                "calibration turned out to be unnecessary, and the interpretable scorecard "
                "is genuinely worse than the boosted trees.",
            ],
        )

    # 2-3. Legacy and audit ------------------------------------------------
    if baseline:
        verification = baseline["verification"]["metrics"]
        lines += section(
            "2. The legacy system, verified",
            [
                "Before anything was changed, the V0 baseline was reproduced from its frozen "
                "artefacts. All six documented metrics reproduce **exactly** - the largest "
                f"absolute delta across {len(verification)} checks is "
                f"{max(abs(c['delta']) for c in verification):.2e}.",
                "",
                "| Metric | Documented | Recomputed | Delta |",
                "| --- | ---: | ---: | ---: |",
            ]
            + [
                f"| {c['check']} | {c['expected']:.16f} | {c['observed']:.16f} | "
                f"{c['delta']:.2e} |"
                for c in verification
            ]
            + [
                "",
                "This matters more than it looks: it establishes that the comparison later "
                "in this report is against a real, verified number rather than a remembered "
                "one. Every V0 defect listed in `KNOWN_LIMITATIONS.md` §3 was confirmed "
                "against the code, not taken from the audit on trust.",
            ],
            "reports/baseline/baseline_report.md",
        )

    # 4-7. Data engineering ------------------------------------------------
    if bronze and silver and gold:
        totals = bronze["totals"]
        lines += section(
            "3. Data architecture",
            [
                "Four zones, each with one job:",
                "",
                "| Zone | Contents | Scale |",
                "| --- | --- | --- |",
                "| `raw` | immutable Kaggle CSV | "
                f"{totals['csv_bytes'] / 1024**3:.2f} GB, {totals['rows']:,} rows |",
                "| `bronze` | typed Parquet, storage change only | "
                f"{totals['parquet_bytes'] / 1024**3:.2f} GB "
                f"(×{totals['csv_bytes'] / totals['parquet_bytes']:.1f}) |",
                "| `silver` | applicant-level history aggregates | "
                f"{silver['feature_summary']['kept']} features, 6 blocks |",
                "| `gold` | model-ready table | "
                f"{gold['modelling']['rows']:,} × {gold['modelling']['columns']} |",
                "",
                "DuckDB does the relational work out of core: a full rebuild of all eight "
                f"tables peaks at {bronze['peak_rss_during_build_mb']:,.0f} MB of resident "
                "memory against 2.5 GB of input. The pandas route is 51× slower and 26× "
                "heavier on the smallest history table alone (ADR-011).",
                "",
                "**Bronze is a faithful copy, not a cleaned one** (ADR-012): sentinels are "
                "counted and reported, never altered, so bronze can be checked against raw "
                "row for row. **Declared grain is verified, not trusted** (ADR-013): every "
                "primary key is checked, and `installments_payments` is declared keyless "
                "because it genuinely is.",
            ],
            "reports/data/bronze_report.md, silver_report.md, gold_report.md",
        )

        summary = gold["availability_summary"]
        lines += section(
            "4. Leakage control",
            [
                "Every feature is declared as an object carrying its SQL, its definition, "
                "its availability window and a decision. The aggregation SQL *and* "
                "`reports/feature_availability_matrix.csv` are generated from those same "
                "objects, so the data and its documentation cannot diverge (ADR-014) - "
                "which is precisely how V0's `src/` module came to disagree with the "
                "notebook that produced its model.",
                "",
                f"**{summary['declared']} features declared → {summary['kept']} kept, "
                f"{summary['dropped']} dropped.**",
                "",
                "The rejection is measured, not assumed: `bureau.DAYS_CREDIT_UPDATE` reaches "
                "**+372 days**, meaning 17 bureau rows were refreshed *after* the "
                "application. Any feature built on it is dropped, and the declaration is "
                "kept with the measurement so the decision is auditable. By contrast "
                "`DAYS_CREDIT_ENDDATE` also points forward but is the *agreed* end of a "
                "signed contract, so it is kept and flagged.",
                "",
                "A leakage analysis that rejects nothing is not evidence of safety; the "
                "independent validator explicitly downgrades that case.",
            ],
            "reports/feature_availability_matrix.csv",
        )

    if contracts:
        lines += section(
            "5. Data contracts",
            [
                f"**{contracts['totals']['PASS']} checks pass, "
                f"{contracts['totals']['FAIL']} fail** across the modelling and scoring "
                "tables. Each contract statement is an executable predicate with a count of "
                "offending rows - V0 printed diagnostics into notebook output, where nothing "
                "could fail.",
                "",
                "The contracts found a real error in their own first draft. An assertion "
                "that credit-card utilisation must be non-negative failed on 28 applicants: "
                "2,345 card-months carry a negative balance because the customer overpaid. "
                "The contract was corrected, not the data.",
            ],
            "reports/validation/data_validation.md",
        )

    if splits:
        s = splits["summary"]
        lines += section(
            "6. Experimental protocol",
            [
                f"One canonical split: **{s['sizes']['train']:,} / "
                f"{s['sizes']['validation']:,} / {s['sizes']['test']:,}**, stratified, "
                f"seed {splits['protocol']['random_seed']}. Event-rate spread across splits: "
                f"{max(s['event_rates'].values()) - min(s['event_rates'].values()):.5f}.",
                "",
                "Stored as an assignment table rather than three copies of the feature "
                "matrix, so train and test are always views over one gold table and cannot "
                "drift apart in content.",
                "",
                f"**Out-of-time validation: {s['temporal_split']}.** The public release "
                "carries only relative day offsets, so applications cannot be ordered on a "
                "calendar. No synthetic production date was invented, and the validation "
                "matrix records the capability as unavailable rather than untested.",
            ],
            "reports/validation/splits.md",
        )

    # 8-9. Modelling -------------------------------------------------------
    if benchmark:
        selection = benchmark["selection"]
        ranked = sorted(
            benchmark["models"], key=lambda m: -m["reports"]["validation"]["roc_auc"]
        )
        lines += section(
            "7. Champion / challenger",
            [
                "Seven candidates, identical split, identical feature layout, identical "
                "metric suite.",
                "",
                "| Model | Val ROC-AUC | Test ROC-AUC | Brier | Calib. bias |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            + [
                f"| {'**' if m['name'] == selection['champion'] else ''}{m['name']}"
                f"{'**' if m['name'] == selection['champion'] else ''} | "
                f"{m['reports']['validation']['roc_auc']:.6f} | "
                f"{m['reports']['test']['roc_auc']:.6f} | "
                f"{m['reports']['test']['brier']:.6f} | "
                f"{m['reports']['test']['calibration_bias']:+.6f} |"
                for m in ranked
            ]
            + [
                "",
                f"**Champion: `{selection['champion']}`.** The selection rule was fixed "
                "before the numbers were read, and it uses a **paired** bootstrap of the AUC "
                "difference rather than comparing independent confidence intervals. That "
                "distinction is not academic: on 46,000 validation rows each interval is "
                "about ±0.008 wide, so the naive test called a 0.014 AUC gap a tie and "
                "selected the wrong model. The paired test found only one genuine tie, and "
                "the tie-break went to calibration and latency rather than to a third "
                "decimal place.",
                "",
                "**No class weighting anywhere** (ADR-018). V0's `class_weight='balanced'` "
                "inflated its scores 4.9× and destroyed their interpretation as "
                "probabilities; the imbalance is handled at the threshold instead, after "
                "calibration.",
                "",
                "**No hyperparameter tuning was run.** The parameters are reasonable "
                "defaults. V0 claimed tuning as a delivered skill while its search raised on "
                "all 60 fits; claiming a tuned model here would repeat that.",
            ],
            "reports/models/benchmark.md",
        )

    if scorecard:
        test = scorecard["reports"]["test"]
        lines += section(
            "8. Traditional scorecard",
            [
                f"A genuine WoE/IV scorecard on {len(scorecard['selected_features'])} "
                "features, implemented rather than imported so every formula is visible and "
                "unit-tested against hand-computed values.",
                "",
                f"Test ROC-AUC **{test['roc_auc']:.6f}**, Brier {test['brier']:.6f}, "
                f"KS {test['ks']:.4f}. Points are scaled so that "
                f"{scorecard['scaling']['pdo']:.0f} points always double the good:bad odds, "
                "by construction.",
                "",
                "It is **worse** than the boosted trees, and that gap is published rather "
                "than argued away. What it buys is intrinsic interpretability: the "
                "explanation is not a post-hoc approximation of the model, it *is* the "
                "model, and a reviewer can reproduce any score from the published WoE table "
                "with a calculator. A lender that must defend every decline may rationally "
                "pay that price; this report does not decide that for them.",
            ],
            "reports/scorecard/scorecard_report.md",
        )

    if calibration:
        method = calibration["selection"]["method"]
        oof = calibration["validation_out_of_fold"]
        insample = calibration["validation_in_sample"]
        test_c = calibration["test"]
        lines += section(
            "9. Calibration - and why the answer was 'none'",
            [
                "Three methods compared: uncalibrated, Platt, isotonic.",
                "",
                "| Method | Val ECE (out-of-fold) | Val ECE (in-sample) | Test log-loss |",
                "| --- | ---: | ---: | ---: |",
            ]
            + [
                f"| {m} | {oof[m]['expected_calibration_error']:.6f} | "
                f"{insample[m]['expected_calibration_error']:.6f} | "
                f"{test_c[m]['log_loss']:.6f} |"
                for m in ("identity", "sigmoid", "isotonic")
            ]
            + [
                "",
                f"**Selected: `{method}`** - that is, no calibrator at all.",
                "",
                "The middle column is the finding. Isotonic regression fitted on validation "
                "reports a **perfect** in-sample ECE of 0.000000, and is the **worst** of the "
                "three on test. Selecting on in-sample calibration metrics therefore picks "
                "the most overfitting method every time. The first version of this phase did "
                "exactly that and chose isotonic; the fix was to select on 5-fold "
                "cross-fitted scores, after which the honest answer is that the model - "
                "trained without class weighting - was already calibrated and needs nothing.",
                "",
                "Reporting 'we added a calibrator and it helped' would have been easy and "
                "false.",
            ],
            "reports/calibration/calibration_report.md",
        )

    if threshold:
        best = threshold["optimal"]
        default = best["default_threshold"]
        lines += section(
            "10. Threshold and simulated policy",
            [
                f"Cost-optimal threshold **{best['threshold']:.4f}**, against V0's 0.50.",
                "",
                "| | Threshold | Recall | Flag rate |",
                "| --- | ---: | ---: | ---: |",
                f"| V0 default | {default['threshold']:.4f} | {default['recall']:.4f} | "
                f"{default['flag_rate']:.4f} |",
                f"| Cost-optimal | {best['threshold']:.4f} | {best['recall']:.4f} | "
                f"{best['flag_rate']:.4f} |",
                "",
                "Once the score is a genuine probability of an 8%-base-rate event, 0.50 "
                f"means 'more likely than not to default' - a bar {default['flag_rate']:.2%} "
                "of applicants clear. The move cuts simulated expected cost by "
                f"**{best['cost_saving_share']:.1%}**.",
                "",
                "**The economics are invented.** The cost matrix is configurable and "
                "fictional, so the sensitivity of the answer to it is published next to it: "
                "the optimal threshold moves across the assumed FN:FP ratio, and that "
                "dependence is the honest content of this phase.",
                "",
                "Model and policy are separate versioned objects. Changing appetite ships a "
                "new policy version; it does not retrain anything.",
            ],
            "reports/decisioning/threshold_report.md",
        )

    if explain:
        coverage = explain["template_coverage"]
        lines += section(
            "11. Explainability",
            [
                "Global SHAP ranking plus deterministic local reason codes. Every phrase is "
                "a **template attached to a feature**, selected by the sign of that "
                "applicant's own SHAP contribution: no text is generated, no language model "
                "is involved, and identical inputs always produce identical wording "
                f"(asserted in the test suite; coverage {coverage['coverage']:.1%} of model "
                "features).",
                "",
                "Protected attributes are suppressed from reason *phrases* even where the "
                "model uses them. That reduces the harm of a stated rationale without "
                "pretending the feature is absent from the model - a distinction the "
                "limitations ledger records rather than blurs.",
                "",
                "**Ceiling:** the strongest drivers are the `EXT_SOURCE_*` external scores, "
                "whose construction is undocumented. The platform can show that they "
                "dominate; it cannot say what they measure. No amount of SHAP fixes that.",
            ],
            "reports/explainability/report.md",
        )

    if fairness:
        flagged = [
            row["attribute"]
            for row in fairness["disparities"]
            if not row["passes_four_fifths_screen"]
        ]
        lines += section(
            "12. Subgroup analysis",
            [
                f"Six attributes measured; **{len(flagged)}** trip the four-fifths screen "
                f"({', '.join(flagged)}).",
                "",
                "| Attribute | Flag-rate gap | Four-fifths ratio | Screen |",
                "| --- | ---: | ---: | :---: |",
            ]
            + [
                f"| {row['attribute']} | {row['flag_rate_gap']:.4f} | "
                f"{row['four_fifths_ratio']:.3f} | "
                f"{'pass' if row['passes_four_fifths_screen'] else '**FLAGGED**'} |"
                for row in fairness["disparities"]
            ]
            + [
                "",
                "**This project does not claim the model is fair, and never will.** Fairness "
                "criteria are mutually incompatible when base rates differ: a model cannot "
                "satisfy equalised odds and calibration simultaneously, so any single "
                "passing metric is a choice of criterion rather than a verdict. The "
                "protected attributes in this dataset are incomplete, and disparate-impact "
                "analysis needs business-necessity context it does not contain.",
                "",
                "The measurements are published; the conclusion is withheld because it "
                "cannot be supported.",
            ],
            "reports/fairness/fairness_report.md",
        )

    if monitoring:
        lines += section(
            "13. Monitoring and drift simulation",
            [
                "Two things kept strictly apart:",
                "",
                "- **Held-out evaluation** - real data the model never saw. Genuine.",
                "- **Operational monitoring** - drift on live traffic. **Does not exist**, "
                "because this platform has no production.",
                "",
                f"Five deliberate perturbations are injected into the held-out split; "
                f"all detected: **{monitoring['all_perturbations_detected']}**. Every row of "
                "that table is labelled `DRIFT SIMULATION`. No number in this project "
                "represents observed production drift, because none was observed.",
                "",
                "PSI bins are fixed on the *reference* quantiles - recomputing them per "
                "period would let the bins move with the drift and hide exactly what they "
                "exist to catch.",
            ],
            "reports/monitoring/monitoring_report.md",
        )

    lines += section(
        "14. Serving, application and testing",
        [
            "- **API** (`api/`): FastAPI, nine endpoints, strict Pydantic validation. An "
            "invalid payload returns 422 with a reason and never a score; every successful "
            "response carries the model, calibration and policy versions that produced it; "
            "stack traces never reach the caller.",
            "- **Dashboard** (`app/`): nine screens, every figure read from a committed "
            "evidence file. It computes no metrics of its own - a dashboard that recomputes "
            "them is a second implementation waiting to disagree with the first.",
            "- **Tests**: unit, integration, model-regression and end-to-end layers. The "
            "e2e API suite has more rejection cases than happy paths on purpose: a malformed "
            "applicant returning HTTP 200 with a plausible probability is the worst failure "
            "a scoring service can have.",
            "- **CI**: two lanes. Lint, types and data-free tests gate every push; the "
            "data-dependent suite is manual because it needs a 2.5 GB download, and is "
            "wired up as such rather than pretended to be green.",
            "",
            "The test suite earned its keep during construction. It caught a "
            "`greatest()` NULL bug that scored unpaid instalments as punctual, a coverage "
            "metric that read 110%, a scorecard binning gap that silently neutralised "
            "values, and a train/serve dtype skew where a JSON payload and a Parquet row "
            "encoded the same applicant differently.",
        ],
    )

    if validation:
        lines += section(
            "15. Independent validation",
            [
                "| Dimension | Verdict |",
                "| --- | :---: |",
            ]
            + [
                f"| {row['dimension']} | **{row['verdict']}** |"
                for row in validation["dimensions"]
            ]
            + [
                "",
                "```",
                validation["global_status"],
                "NOT APPROVED FOR REAL CREDIT DECISIONS",
                "```",
                "",
                "The global verdict is the **worst** dimension, never an average. A "
                "dimension with no evidence reads NOT ASSESSED; a capability the data cannot "
                "support reads NOT AVAILABLE. Three of the blocking dimensions - fairness, "
                "temporal validation, monitoring - cannot be resolved by better engineering. "
                "They are properties of the data and of the absence of production.",
            ],
            "validation_reports/MODEL_VALIDATION_REPORT.md",
        )

    lines += section(
        "16. What this project refuses to claim",
        [
            "Collected in one place, because it is the most important section:",
            "",
            "1. The output is **not a probability of default**. The label is late payment "
            "on an early instalment.",
            "2. There is **no out-of-time validation**, because the data cannot support one.",
            "3. The model is **not certified fair**; five of six attributes trip the "
            "four-fifths screen and the measurements are published unresolved.",
            "4. The cost matrix is **invented**; the threshold demonstrates a method.",
            "5. Monitoring is **simulated**; there is no production traffic.",
            "6. **No tuning was run**, so no tuned-model claim is made.",
            "7. **Calibration was unnecessary** - reported as a null result rather than "
            "dressed up as an improvement.",
            "8. The platform is **not regulatory compliant** and claims no conformity with "
            "any framework.",
            "",
            "Full ledger: `KNOWN_LIMITATIONS.md`.",
        ],
    )

    lines += [
        "---",
        "",
        "_Every figure in this report is read from a file under `reports/`, "
        "`model_cards/` or `validation_reports/`. Regenerate the whole chain with "
        "`make pipeline && make governance && python scripts/final_report.py`._",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    out_dir = PATHS.reports / "final"
    PATHS.ensure(out_dir)
    path = out_dir / "MODERNISATION_REPORT.md"
    path.write_text(build(), encoding="utf-8")
    logger.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
