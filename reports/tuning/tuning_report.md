# Hyperparameter Optimisation

Generated: `2026-10-05T07:50:25+00:00` | model: `lightgbm` | runtime: 908s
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
| Untuned baseline | 0.763211 |
| Best trial | 0.772647 |
| **Improvement** | **+0.009436** |
| Noise floor | 0.002 |

**accepted: cross-validated AUC improved by +0.0094, above the 0.002 noise floor**

### Best parameters found

| Parameter | Value |
| --- | --- |
| `colsample_bytree` | 0.8108113361902408 |
| `learning_rate` | 0.025651999117121592 |
| `max_depth` | 7 |
| `min_child_samples` | 40 |
| `n_estimators` | 550 |
| `num_leaves` | 15 |
| `reg_alpha` | 3.5103704133111884 |
| `reg_lambda` | 0.035088813636988965 |
| `subsample` | 0.8500201044096009 |

## 4. Confirmation on validation

| | Train ROC-AUC | Validation ROC-AUC | Overfitting gap |
| --- | ---: | ---: | ---: |
| baseline | 0.861903 | 0.782481 | +0.079422 |
| tuned | 0.808374 | 0.780864 | +0.027510 |

### Did the cross-validated gain transfer?

| | Cross-validated | Validation |
| --- | ---: | ---: |
| Improvement | +0.009436 | -0.001617 |

**No.** The search improved cross-validated AUC by +0.0094 on the subsample it optimised over, and moved validation AUC by -0.001617 - which is not a gain. Two things explain the gap and both matter: the study ran on a subsample of the training split, and 25 trials of TPE on a 9-dimensional space is a light search. Reporting the CV number alone would have overstated the result by two orders of magnitude.

**But the overfitting gap fell from 0.0794 to 0.0275** (-0.0519, a 65% reduction) for a validation-AUC change of -0.0016, inside the noise floor. The search chose heavier regularisation - `reg_alpha` 3.51, `max_depth` 7, `num_leaves` 15 - and that is a real improvement in the dimension the independent validator flags as `REVIEW`, even though it is not an improvement in the dimension the objective was measuring.

The champion is therefore **not** swapped: on the selection metric (validation ROC-AUC) the two models are tied, and a tie is not a reason to change what is serving. The tuned artefact is kept as a documented alternative for anyone who would rather trade nothing for a tighter generalisation gap.

## 5. Artefact

- `artifacts/models/lightgbm_tuned.joblib`
- SHA-256 `8526a5bfeabc70f1c603096749f51f03f36f7bc0c9f23ec82be2ca08fad8a8c2`
