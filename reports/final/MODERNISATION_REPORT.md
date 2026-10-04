# Credit Risk Decision Intelligence Platform
## Part B - Modernisation Report

_Generated on 2026-08-19T19:58:35+00:00 from committed evidence files. Part A (the forensic audit of the legacy system) is `reports/FINAL_PROJECT_REPORT.pdf`._

---

## 1. Executive summary

The starting point was an offline notebook study: four notebooks, one of eight available tables, a class-weighted score presented as a probability, a threshold left at the library default, and no way to score a new applicant without re-running cells in the right order.

The result is a platform that engineers all eight tables into an auditable feature store, enforces data contracts, controls leakage by declaration, compares seven models on one split with a paired significance test, tests calibration honestly, chooses a threshold on cost, explains each decision deterministically, measures subgroup behaviour, serves through an API, and grades itself conservatively.

| | V0 | V2 |
| --- | ---: | ---: |
| Test ROC-AUC | 0.771109 | **0.785439** |
| Test PR-AUC | 0.253061 | 0.276978 |
| Test Brier | 0.183805 | 0.065997 |
| Calibration bias | +0.3112 | -0.000339 |
| Top-decile lift | 3.47 | 3.66 |

The headline gain is **+0.014329** ROC-AUC, and essentially all of it comes from the relational history the legacy system never opened - not from a better algorithm, and not from tuning, which was never run.

Two findings run the other way and are reported because they are true: calibration turned out to be unnecessary, and the interpretable scorecard is genuinely worse than the boosted trees.

## 2. The legacy system, verified

_Evidence: `reports/baseline/baseline_report.md`_

Before anything was changed, the V0 baseline was reproduced from its frozen artefacts. All six documented metrics reproduce **exactly** - the largest absolute delta across 6 checks is 0.00e+00.

| Metric | Documented | Recomputed | Delta |
| --- | ---: | ---: | ---: |
| test_roc_auc | 0.7711093656025646 | 0.7711093656025646 | 0.00e+00 |
| test_pr_auc | 0.2530608753548990 | 0.2530608753548990 | 0.00e+00 |
| test_accuracy | 0.7241962408134065 | 0.7241962408134065 | 0.00e+00 |
| test_precision | 0.1796952869144240 | 0.1796952869144240 | 0.00e+00 |
| test_recall | 0.6777658431793770 | 0.6777658431793770 | 0.00e+00 |
| test_f1 | 0.2840742824985931 | 0.2840742824985931 | 0.00e+00 |

This matters more than it looks: it establishes that the comparison later in this report is against a real, verified number rather than a remembered one. Every V0 defect listed in `KNOWN_LIMITATIONS.md` §3 was confirmed against the code, not taken from the audit on trust.

## 3. Data architecture

_Evidence: `reports/data/bronze_report.md, silver_report.md, gold_report.md`_

Four zones, each with one job:

| Zone | Contents | Scale |
| --- | --- | --- |
| `raw` | immutable Kaggle CSV | 2.50 GB, 58,489,893 rows |
| `bronze` | typed Parquet, storage change only | 0.52 GB (×4.8) |
| `silver` | applicant-level history aggregates | 87 features, 6 blocks |
| `gold` | model-ready table | 307,511 × 235 |

DuckDB does the relational work out of core: a full rebuild of all eight tables peaks at 623 MB of resident memory against 2.5 GB of input. The pandas route is 51× slower and 26× heavier on the smallest history table alone (ADR-011).

**Bronze is a faithful copy, not a cleaned one** (ADR-012): sentinels are counted and reported, never altered, so bronze can be checked against raw row for row. **Declared grain is verified, not trusted** (ADR-013): every primary key is checked, and `installments_payments` is declared keyless because it genuinely is.

## 4. Leakage control

_Evidence: `reports/feature_availability_matrix.csv`_

Every feature is declared as an object carrying its SQL, its definition, its availability window and a decision. The aggregation SQL *and* `reports/feature_availability_matrix.csv` are generated from those same objects, so the data and its documentation cannot diverge (ADR-014) - which is precisely how V0's `src/` module came to disagree with the notebook that produced its model.

**108 features declared → 107 kept, 1 dropped.**

The rejection is measured, not assumed: `bureau.DAYS_CREDIT_UPDATE` reaches **+372 days**, meaning 17 bureau rows were refreshed *after* the application. Any feature built on it is dropped, and the declaration is kept with the measurement so the decision is auditable. By contrast `DAYS_CREDIT_ENDDATE` also points forward but is the *agreed* end of a signed contract, so it is kept and flagged.

A leakage analysis that rejects nothing is not evidence of safety; the independent validator explicitly downgrades that case.

## 5. Data contracts

_Evidence: `reports/validation/data_validation.md`_

**246 checks pass, 0 fail** across the modelling and scoring tables. Each contract statement is an executable predicate with a count of offending rows - V0 printed diagnostics into notebook output, where nothing could fail.

The contracts found a real error in their own first draft. An assertion that credit-card utilisation must be non-negative failed on 28 applicants: 2,345 card-months carry a negative balance because the customer overpaid. The contract was corrected, not the data.

## 6. Experimental protocol

_Evidence: `reports/validation/splits.md`_

One canonical split: **215,258 / 46,127 / 46,126**, stratified, seed 42. Event-rate spread across splits: 0.00002.

Stored as an assignment table rather than three copies of the feature matrix, so train and test are always views over one gold table and cannot drift apart in content.

**Out-of-time validation: NOT AVAILABLE - dataset carries no absolute dates (ADR-005).** The public release carries only relative day offsets, so applications cannot be ordered on a calendar. No synthetic production date was invented, and the validation matrix records the capability as unavailable rather than untested.

## 7. Champion / challenger

_Evidence: `reports/models/benchmark.md`_

Seven candidates, identical split, identical feature layout, identical metric suite.

| Model | Val ROC-AUC | Test ROC-AUC | Brier | Calib. bias |
| --- | ---: | ---: | ---: | ---: |
| **lightgbm** | 0.786576 | 0.785439 | 0.065997 | -0.000339 |
| xgboost | 0.785418 | 0.785701 | 0.065945 | -0.000955 |
| catboost | 0.781655 | 0.779308 | 0.066340 | +0.000229 |
| logistic_regression | 0.772810 | 0.770227 | 0.067199 | +0.000554 |
| random_forest | 0.763720 | 0.760847 | 0.068066 | +0.000385 |
| decision_tree | 0.727223 | 0.728910 | 0.069582 | +0.000075 |
| dummy_prior | 0.500000 | 0.500000 | 0.074199 | +0.000017 |

**Champion: `lightgbm`.** The selection rule was fixed before the numbers were read, and it uses a **paired** bootstrap of the AUC difference rather than comparing independent confidence intervals. That distinction is not academic: on 46,000 validation rows each interval is about ±0.008 wide, so the naive test called a 0.014 AUC gap a tie and selected the wrong model. The paired test found only one genuine tie, and the tie-break went to calibration and latency rather than to a third decimal place.

**No class weighting anywhere** (ADR-018). V0's `class_weight='balanced'` inflated its scores 4.9× and destroyed their interpretation as probabilities; the imbalance is handled at the threshold instead, after calibration.

**No hyperparameter tuning was run.** The parameters are reasonable defaults. V0 claimed tuning as a delivered skill while its search raised on all 60 fits; claiming a tuned model here would repeat that.

## 8. Traditional scorecard

_Evidence: `reports/scorecard/scorecard_report.md`_

A genuine WoE/IV scorecard on 15 features, implemented rather than imported so every formula is visible and unit-tested against hand-computed values.

Test ROC-AUC **0.748558**, Brier 0.068563, KS 0.3729. Points are scaled so that 20 points always double the good:bad odds, by construction.

It is **worse** than the boosted trees, and that gap is published rather than argued away. What it buys is intrinsic interpretability: the explanation is not a post-hoc approximation of the model, it *is* the model, and a reviewer can reproduce any score from the published WoE table with a calculator. A lender that must defend every decline may rationally pay that price; this report does not decide that for them.

## 9. Calibration - and why the answer was 'none'

_Evidence: `reports/calibration/calibration_report.md`_

Three methods compared: uncalibrated, Platt, isotonic.

| Method | Val ECE (out-of-fold) | Val ECE (in-sample) | Test log-loss |
| --- | ---: | ---: | ---: |
| identity | 0.004728 | 0.004728 | 0.237609 |
| sigmoid | 0.004906 | 0.004513 | 0.237621 |
| isotonic | 0.004157 | 0.000000 | 0.242712 |

**Selected: `identity`** - that is, no calibrator at all.

The middle column is the finding. Isotonic regression fitted on validation reports a **perfect** in-sample ECE of 0.000000, and is the **worst** of the three on test. Selecting on in-sample calibration metrics therefore picks the most overfitting method every time. The first version of this phase did exactly that and chose isotonic; the fix was to select on 5-fold cross-fitted scores, after which the honest answer is that the model - trained without class weighting - was already calibrated and needs nothing.

Reporting 'we added a calibrator and it helped' would have been easy and false.

## 10. Threshold and simulated policy

_Evidence: `reports/decisioning/threshold_report.md`_

Cost-optimal threshold **0.0830**, against V0's 0.50.

| | Threshold | Recall | Flag rate |
| --- | ---: | ---: | ---: |
| V0 default | 0.5000 | 0.0411 | 0.0057 |
| Cost-optimal | 0.0830 | 0.7017 | 0.2983 |

Once the score is a genuine probability of an 8%-base-rate event, 0.50 means 'more likely than not to default' - a bar 0.57% of applicants clear. The move cuts simulated expected cost by **37.9%**.

**The economics are invented.** The cost matrix is configurable and fictional, so the sensitivity of the answer to it is published next to it: the optimal threshold moves across the assumed FN:FP ratio, and that dependence is the honest content of this phase.

Model and policy are separate versioned objects. Changing appetite ships a new policy version; it does not retrain anything.

## 11. Explainability

_Evidence: `reports/explainability/report.md`_

Global SHAP ranking plus deterministic local reason codes. Every phrase is a **template attached to a feature**, selected by the sign of that applicant's own SHAP contribution: no text is generated, no language model is involved, and identical inputs always produce identical wording (asserted in the test suite; coverage 32.6% of model features).

Protected attributes are suppressed from reason *phrases* even where the model uses them. That reduces the harm of a stated rationale without pretending the feature is absent from the model - a distinction the limitations ledger records rather than blurs.

**Ceiling:** the strongest drivers are the `EXT_SOURCE_*` external scores, whose construction is undocumented. The platform can show that they dominate; it cannot say what they measure. No amount of SHAP fixes that.

## 12. Subgroup analysis

_Evidence: `reports/fairness/fairness_report.md`_

Six attributes measured; **5** trip the four-fifths screen (age_band, region_rating, education, family_status, gender).

| Attribute | Flag-rate gap | Four-fifths ratio | Screen |
| --- | ---: | ---: | :---: |
| age_band | 0.3485 | 0.286 | **FLAGGED** |
| region_rating | 0.2797 | 0.356 | **FLAGGED** |
| education | 0.2058 | 0.464 | **FLAGGED** |
| family_status | 0.1848 | 0.511 | **FLAGGED** |
| gender | 0.1394 | 0.645 | **FLAGGED** |
| income_band | 0.0406 | 0.874 | pass |

**This project does not claim the model is fair, and never will.** Fairness criteria are mutually incompatible when base rates differ: a model cannot satisfy equalised odds and calibration simultaneously, so any single passing metric is a choice of criterion rather than a verdict. The protected attributes in this dataset are incomplete, and disparate-impact analysis needs business-necessity context it does not contain.

The measurements are published; the conclusion is withheld because it cannot be supported.

## 13. Monitoring and drift simulation

_Evidence: `reports/monitoring/monitoring_report.md`_

Two things kept strictly apart:

- **Held-out evaluation** - real data the model never saw. Genuine.
- **Operational monitoring** - drift on live traffic. **Does not exist**, because this platform has no production.

Five deliberate perturbations are injected into the held-out split; all detected: **True**. Every row of that table is labelled `DRIFT SIMULATION`. No number in this project represents observed production drift, because none was observed.

PSI bins are fixed on the *reference* quantiles - recomputing them per period would let the bins move with the drift and hide exactly what they exist to catch.

## 14. Serving, application and testing

- **API** (`api/`): FastAPI, nine endpoints, strict Pydantic validation. An invalid payload returns 422 with a reason and never a score; every successful response carries the model, calibration and policy versions that produced it; stack traces never reach the caller.
- **Dashboard** (`app/`): nine screens, every figure read from a committed evidence file. It computes no metrics of its own - a dashboard that recomputes them is a second implementation waiting to disagree with the first.
- **Tests**: unit, integration, model-regression and end-to-end layers. The e2e API suite has more rejection cases than happy paths on purpose: a malformed applicant returning HTTP 200 with a plausible probability is the worst failure a scoring service can have.
- **CI**: two lanes. Lint, types and data-free tests gate every push; the data-dependent suite is manual because it needs a 2.5 GB download, and is wired up as such rather than pretended to be green.

The test suite earned its keep during construction. It caught a `greatest()` NULL bug that scored unpaid instalments as punctual, a coverage metric that read 110%, a scorecard binning gap that silently neutralised values, and a train/serve dtype skew where a JSON payload and a Parquet row encoded the same applicant differently.

## 15. Independent validation

_Evidence: `validation_reports/MODEL_VALIDATION_REPORT.md`_

| Dimension | Verdict |
| --- | :---: |
| Legacy baseline reproducibility | **PASS** |
| Data integrity | **PASS** |
| Data contracts | **PASS** |
| Leakage control | **PASS** |
| Experimental protocol | **PASS** |
| Discrimination | **REVIEW** |
| Calibration | **PASS** |
| Threshold / policy | **PASS** |
| Explainability | **REVIEW** |
| Subgroup performance | **REVIEW** |
| Inference contract | **PASS** |
| Hyperparameter optimisation | **PASS** |
| Model registry | **PASS** |
| Audit trail | **PASS** |
| Temporal / out-of-time validation | **NOT AVAILABLE** |
| Monitoring | **SIMULATED** |

```
APPROVED FOR DEMONSTRATION ONLY
NOT APPROVED FOR REAL CREDIT DECISIONS
```

The global verdict is the **worst** dimension, never an average. A dimension with no evidence reads NOT ASSESSED; a capability the data cannot support reads NOT AVAILABLE. Three of the blocking dimensions - fairness, temporal validation, monitoring - cannot be resolved by better engineering. They are properties of the data and of the absence of production.

## 16. What this project refuses to claim

Collected in one place, because it is the most important section:

1. The output is **not a probability of default**. The label is late payment on an early instalment.
2. There is **no out-of-time validation**, because the data cannot support one.
3. The model is **not certified fair**; five of six attributes trip the four-fifths screen and the measurements are published unresolved.
4. The cost matrix is **invented**; the threshold demonstrates a method.
5. Monitoring is **simulated**; there is no production traffic.
6. **No tuning was run**, so no tuned-model claim is made.
7. **Calibration was unnecessary** - reported as a null result rather than dressed up as an improvement.
8. The platform is **not regulatory compliant** and claims no conformity with any framework.

Full ledger: `KNOWN_LIMITATIONS.md`.

---

_Every figure in this report is read from a file under `reports/`, `model_cards/` or `validation_reports/`. Regenerate the whole chain with `make pipeline && make governance && python scripts/final_report.py`._
