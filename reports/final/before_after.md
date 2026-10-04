# Before / After

_Generated on 2026-08-19T19:58:34+00:00 from committed evidence files._

## 1. The rule for this page

Every "after" claim below names the artefact that proves it. A claim without a file is listed as **unverified**, not quietly dropped and not asserted anyway. Currently **28 of 28** claims are backed by a committed artefact.

## 2. Before

```
4 notebooks, business logic in cell order
1 of 8 tables used (97% of the data never opened)
153 features from application_train alone
imputation and encoding fitted before the split (leakage)
class-weighted score presented as a probability (bias +0.311)
threshold 0.50, chosen by library default
no reusable inference path - scoring needed the notebooks
hyperparameter search that raised on all 60 fits
475 MB SMOTE artefact, never trained on
no tests, no CI, no registry, no monitoring, no API, no app
documentation contradicted by the code in ~10 places
```

## 3. After

| Claim | Evidence | Detail |
| --- | --- | --- |
| Relational data pipeline over all 8 tables | `reports/data/bronze_manifest.json` | 58.5M rows profiled |
| Applicant-level history features | `reports/data/silver_manifest.json` | 87 features, 6 blocks |
| Model-ready gold table with history indicators | `reports/data/gold_manifest.json` | 235 columns |
| Feature availability / leakage matrix | `reports/feature_availability_matrix.csv` | 108 features assessed |
| Executable data contracts | `reports/validation/data_validation.json` | 246 checks |
| One canonical, stratified split | `reports/validation/splits.json` | 70/15/15, seed 42 |
| Reusable leakage-safe pipeline | `reports/validation/inference_contract.json` | raw row scores end to end |
| Champion/challenger benchmark | `reports/models/benchmark.json` | 7 models, paired bootstrap |
| Traditional WoE/IV scorecard | `reports/scorecard/scorecard.json` | 15 features, points |
| Calibration comparison | `reports/calibration/calibration.json` | 3 methods, out-of-fold |
| Cost-based threshold and versioned policy | `reports/decisioning/threshold_lab.json` | expected-cost minimum |
| SHAP explanation + deterministic reason codes | `reports/explainability/validation.json` | determinism asserted |
| Subgroup analysis | `reports/fairness/validation.json` | 6 attributes |
| Drift monitoring + labelled simulation | `reports/monitoring/monitoring.json` | 5 perturbations |
| Model card and data card | `model_cards/MODEL_CARD.md` | generated from evidence |
| Independent validation verdict | `validation_reports/validation.json` | conservative matrix |
| FastAPI service | `api/main.py` | 9 endpoints, strict validation |
| Dashboard | `app/dashboard.py` | 9 screens, reads evidence only |
| Automated test suite | `tests` | unit/integration/model/e2e |
| CI workflow | `.github/workflows/ci.yml` | lint, types, fast tests, API |
| Docker deployment | `docker-compose.yml` | api + dashboard + postgres |
| Deterministic demo mode | `scripts/demo.py` | `make demo` |
| Hyperparameter optimisation | `reports/tuning/study.json` | 25 Optuna trials, CV inside train only |
| Operational database + audit trail | `database/models.py` | 9 tables, prediction -> model + policy FKs |
| Human-in-the-loop review | `reports/validation/audit_summary.json` | overrides require a recorded reason |
| MLflow tracking + model registry | `reports/registry/registry.json` | exactly one champion, enforced |
| Counterfactual explorer | `src/credit_risk/explainability/counterfactual.py` | actionable features only, non-causal |
| GenAI analyst with guardrails | `src/credit_risk/assistant/analyst.py` | retrieval-first, refuses lending questions |

## 4. Definitive model comparison

| Model | Features | Data | Test ROC-AUC | PR-AUC | Brier | KS | Calib. bias | Interpretability | Artefact |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Legacy V0 LightGBM (class-weighted) | 153 | application_train only | 0.771109 | 0.253061 | 0.183805 | 0.4075 | 0.311243 | post-hoc SHAP, notebooks only | 1.0 MB |
| V2 xgboost | 233 | all 8 tables | 0.785701 | 0.278754 | 0.065945 | 0.4323 | -0.000955 | post-hoc SHAP | 1.7 MB |
| V2 lightgbm | 233 | all 8 tables | 0.785439 | 0.276978 | 0.065997 | 0.4381 | -0.000339 | post-hoc SHAP | 1.4 MB |
| V2 catboost | 233 | all 8 tables | 0.779308 | 0.272585 | 0.066340 | 0.4262 | 0.000229 | post-hoc SHAP | 0.5 MB |
| V2 logistic_regression | 233 | all 8 tables | 0.770227 | 0.254576 | 0.067199 | 0.4135 | 0.000554 | post-hoc SHAP | 0.1 MB |
| V2 random_forest | 233 | all 8 tables | 0.760847 | 0.246910 | 0.068066 | 0.3959 | 0.000385 | post-hoc SHAP | 33.0 MB |
| V2 decision_tree | 233 | all 8 tables | 0.728910 | 0.205307 | 0.069582 | 0.3461 | 0.000075 | post-hoc SHAP | 0.1 MB |
| V2 dummy_prior | 233 | all 8 tables | 0.500000 | 0.080714 | 0.074199 | 0.0000 | 0.000017 | post-hoc SHAP | 0.0 MB |
| V2 traditional scorecard | 15 | all 8 tables | 0.748558 | 0.225784 | 0.068563 | 0.3729 | 0.000379 | intrinsic - the explanation is the model | 0.2 MB |
| V2 champion, calibrated (identity) | n/a | all 8 tables | 0.785439 | 0.276978 | 0.065997 | n/a | -0.000339 | post-hoc SHAP + reason codes | 1.4 MB |

## 5. Where the gain came from - and where it did not

The V2 champion (`lightgbm`) reaches test ROC-AUC **0.785439** against V0's **0.771109**: **+0.014329**.

Attributing that honestly matters more than the number:

- **The relational features are the gain.** V0's model family, hyperparameters and split are essentially unchanged; what changed is that the model can now see bureau history, previous applications and repayment behaviour.
- **Removing the leakage cost a little, as expected.** The audit measured V0's pre-split leakage as worth about +0.0008 AUC of optimism. That optimism is gone from the V2 number, so the true improvement is slightly larger than the headline difference.
- **Calibration contributed nothing to discrimination, by construction.** Dropping class weighting fixed the +0.311 bias without moving the ranking.
- **Tuning is not part of this number.** No hyperparameter search was run; the parameters are reasonable defaults. Claiming a tuned model would be false.

## 6. The two results that were not improvements

Reported because they are true, not because they flatter the project:

1. **Calibration turned out to be unnecessary.** Of three methods, the out-of-fold comparison selected `identity` - i.e. *no calibrator*. Isotonic scored a perfect in-sample ECE of 0.000000 and was the **worst** of the three on test. Selecting on in-sample calibration would have shipped the most overfitting option.
2. **The scorecard is genuinely worse.** It reaches a lower AUC than the boosted trees, and that gap is published rather than hidden behind an argument about interpretability being 'good enough'.

The threshold moved from 0.50 to **0.0830**, cutting the simulated expected cost by **37.9%** - under an invented cost matrix whose sensitivity is published alongside it.

## 7. Status

```
APPROVED FOR DEMONSTRATION ONLY
NOT APPROVED FOR REAL CREDIT DECISIONS
```

Blocking dimensions: Discrimination, Explainability, Subgroup performance.

Three of them (fairness, temporal validation, monitoring) cannot be resolved by better engineering - they are properties of the data and of the fact that this platform has no production. Saying so is more useful than engineering around them until they appear to pass.
