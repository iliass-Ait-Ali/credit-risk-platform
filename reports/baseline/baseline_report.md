# Legacy V0 Baseline - Reproduction Record

Generated: `2026-08-19T03:19:31+00:00` | mode: `full` | runtime: 21.5s
Global status: **PASS**

Regenerate with `python scripts/reproduce_baseline.py` (or `make reproduce-baseline`).

## 1. What is being reproduced

The V0 system is an offline notebook study. Its champion artefact (`best_model.joblib`, `lightgbm.sklearn.LGBMClassifier`) is re-scored here on the exact frozen hold-out split it was evaluated on in V0. No retraining occurs.

## 2. Data provenance

| Split | Rows | Event rate |
| --- | ---: | ---: |
| train | 215,257 | 0.080727 |
| validation | 46,127 | 0.080734 |
| test | 46,127 | 0.080734 |

Features: **153**

| Artefact | SHA-256 |
| --- | --- |
| X_train | `afbf2c83ca06f01c1984cf2eb88cde734dcae21fd8d08bcbffe8f8fbd2bfe08a` |
| y_train | `16063e339019064c2f424973fff18f78398aa5a7a510da1398ef49ef2b1dd52f` |
| X_val | `9b033f08a5b71163a56084e4cbc68d294ad4ad8eb123e9bbb18cbb2ecdab8e29` |
| y_val | `d5946a5c8bf696b3c02ee8956ba46eba66ae8093c29450bd9db73915e88b7947` |
| X_test | `e4b7bc79020a470a9473353bf815eb6cbca0cc5e7966085776ab20fd50ab525c` |
| y_test | `63ea1fd32fdd1ed51873816af4166b7586baacf9e72b19a808803b945b9308bd` |
| best_model.joblib | `12ac0b33443cf348b6775e7755c6ce143c8c006512ada2da0e3b46ff098b2983` |

## 3. Documented-vs-recomputed verification

| Check | Documented (V0) | Recomputed | Delta | Status |
| --- | ---: | ---: | ---: | :---: |
| test_roc_auc | 0.7711093656025646 | 0.7711093656025646 | 0.00e+00 | PASS |
| test_pr_auc | 0.2530608753548990 | 0.2530608753548990 | 0.00e+00 | PASS |
| test_accuracy | 0.7241962408134065 | 0.7241962408134065 | 0.00e+00 | PASS |
| test_precision | 0.1796952869144240 | 0.1796952869144240 | 0.00e+00 | PASS |
| test_recall | 0.6777658431793770 | 0.6777658431793770 | 0.00e+00 | PASS |
| test_f1 | 0.2840742824985931 | 0.2840742824985931 | 0.00e+00 | PASS |
| train_rows | 215257 | 215257 | - | PASS |
| validation_rows | 46127 | 46127 | - | PASS |
| test_rows | 46127 | 46127 | - | PASS |
| n_features | 153 | 153 | - | PASS |

## 4. Champion metrics

Decision threshold: `0.5` (V0 default, no business justification - replaced in Phase 11).

| Metric | Validation | Test |
| --- | ---: | ---: |
| roc_auc | 0.766268 | 0.771109 |
| pr_auc | 0.254923 | 0.253061 |
| brier | 0.185422 | 0.183805 |
| log_loss | 0.548740 | 0.545139 |
| ks | 0.396671 | 0.407452 |
| gini | 0.532536 | 0.542219 |
| accuracy | 0.719448 | 0.724196 |
| balanced_accuracy | 0.695171 | 0.703020 |
| precision | 0.174977 | 0.179695 |
| recall | 0.666219 | 0.677766 |
| specificity | 0.724123 | 0.728274 |
| f1 | 0.277160 | 0.284074 |
| top_decile_event_rate | 0.275092 | 0.279861 |
| top_decile_lift | 3.407405 | 3.466477 |
| confusion (TN/FP/FN/TP) | 30705/11698/1243/2481 | 30881/11522/1200/2524 |

Test ROC-AUC 95% bootstrap CI (**1000** resamples): [0.7636, 0.7786].

## 5. Calibration warning

Mean predicted score on test = **0.3920** against an observed event rate of **0.0807** (bias **+0.3112**).

The V0 champion was fitted with `class_weight='balanced'` and never recalibrated. Its raw output ranks applicants but is **not** a probability and must not be reported as a probability of default. Phase 9 addresses this.

## 6. V0 challengers on the same split

| Model | Val ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Brier | Test recall @0.50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **legacy_v0_lightgbm** | 0.766268 | **0.771109** | 0.253061 | 0.183805 | 0.677766 |
| xgboost | 0.763222 | 0.769643 | 0.251544 | 0.176627 | 0.657089 |
| catboost | 0.762191 | 0.766820 | 0.249260 | 0.193361 | 0.695220 |
| logistic_regression | 0.748135 | 0.750594 | 0.224292 | 0.203298 | 0.688776 |
| random_forest | 0.742837 | 0.749383 | 0.223009 | 0.139755 | 0.466165 |
| decision_tree | 0.702199 | 0.710828 | 0.197474 | 0.206402 | 0.655209 |

## 7. Risk deciles (test, champion)

| Decile | n | Events | Event rate | Lift | Cumulative capture |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,613 | 1,291 | 0.2799 | 3.47 | 0.3467 |
| 2 | 4,613 | 721 | 0.1563 | 1.94 | 0.5403 |
| 3 | 4,613 | 488 | 0.1058 | 1.31 | 0.6713 |
| 4 | 4,613 | 356 | 0.0772 | 0.96 | 0.7669 |
| 5 | 4,613 | 264 | 0.0572 | 0.71 | 0.8378 |
| 6 | 4,613 | 201 | 0.0436 | 0.54 | 0.8918 |
| 7 | 4,613 | 158 | 0.0343 | 0.42 | 0.9342 |
| 8 | 4,612 | 109 | 0.0236 | 0.29 | 0.9635 |
| 9 | 4,612 | 102 | 0.0221 | 0.27 | 0.9909 |
| 10 | 4,612 | 34 | 0.0074 | 0.09 | 1.0000 |

## 8. Scope of this record

- This reproduces V0 **evaluation**, not V0 **training**: the notebooks were not re-executed, the persisted estimators were re-scored.
- The V0 preprocessing that produced these matrices fitted imputation medians and label encoders on the full table before splitting (pre-split leakage). The frozen artefacts are kept as-is so the baseline stays comparable; the leakage-free rebuild is Phase 2-4.

_Machine-readable version: `reports/baseline/baseline_metrics.json`._
