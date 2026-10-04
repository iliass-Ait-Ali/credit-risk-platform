# Hyperparameter Optimisation

Generated: `2026-08-19T19:46:48+00:00` | model: `lightgbm` | runtime: 1191s
Verdict: **ACCEPTED**

Regenerate with `python scripts/tune_model.py` (or `make tune`).

## 1. What V0 claimed and what happened

V0 listed hyperparameter optimisation as a delivered skill. Its `RandomizedSearchCV` raised on all 60 fits and the 'optimised' model was never fitted - the claim was documentation, not a result. This phase runs the search properly and reports whatever it finds, including nothing.

## 2. Protocol

- **25 trials** (25 completed, 0 failed), TPE sampler, median pruner, seed 42.
- Objective: **3-fold cross-validated ROC-AUC inside the training split**. The pipeline is rebuilt per fold, so every preprocessing statistic is fitted on that fold's training rows only.
- **The test split is never touched.** The winner is confirmed once on validation.
- Acceptance rule, fixed before the run: an improvement counts only if it exceeds **0.002** ROC-AUC, roughly the standard error of the CV estimate at this sample size.

## 3. Result

| | Cross-validated ROC-AUC |
| --- | ---: |
| Untuned baseline | 0.771725 |
| Best trial | 0.778357 |
| **Improvement** | **+0.006631** |
| Noise floor | 0.002 |

**accepted: cross-validated AUC improved by +0.0066, above the 0.002 noise floor**

### Best parameters found

| Parameter | Value |
| --- | --- |
| `colsample_bytree` | 0.8413350681070435 |
| `learning_rate` | 0.03623995536057886 |
| `max_depth` | 5 |
| `min_child_samples` | 120 |
| `n_estimators` | 600 |
| `num_leaves` | 31 |
| `reg_alpha` | 8.93729575839518 |
| `reg_lambda` | 0.008418026794303412 |
| `subsample` | 0.8944379128554184 |

## 4. Confirmation on validation

| | Train ROC-AUC | Validation ROC-AUC | Overfitting gap |
| --- | ---: | ---: | ---: |
| baseline | 0.863143 | 0.786576 | +0.076567 |
| tuned | 0.838334 | 0.786513 | +0.051821 |

### Did the cross-validated gain transfer?

| | Cross-validated | Validation |
| --- | ---: | ---: |
| Improvement | +0.006631 | -0.000063 |

**No.** The search improved cross-validated AUC by +0.0066 on the subsample it optimised over, and moved validation AUC by -0.000063 - which is nothing. Two things explain the gap and both matter: the study ran on a subsample of the training split, and 25 trials of TPE on a 9-dimensional space is a light search. Reporting the CV number alone would have overstated the result by two orders of magnitude.

**But the overfitting gap fell from 0.0766 to 0.0518** (-0.0247, a 32% reduction) at no cost to validation performance. The search chose heavier regularisation - `reg_alpha` near 9, a shallower tree, larger leaves - and that is a real improvement in the dimension the independent validator flags as `REVIEW`, even though it is not an improvement in the dimension the objective was measuring.

The champion is therefore **not** swapped: on the selection metric (validation ROC-AUC) the two models are tied, and a tie is not a reason to change what is serving. The tuned artefact is kept as a documented alternative for anyone who would rather trade nothing for a tighter generalisation gap.

## 5. Artefact

- `artifacts\models\lightgbm_tuned.joblib`
- SHA-256 `314b9c6a81f11a3e55d7129b7eddbb8409962b024537d955b9b4f68fcc680b35`
