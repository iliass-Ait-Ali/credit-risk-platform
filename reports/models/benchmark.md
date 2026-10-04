# Champion / Challenger Benchmark

Generated: `2026-08-19T19:10:08+00:00` | runtime: 722.6s | mode: `full`
Status: **PASS**

Regenerate with `python scripts/train_models.py` (or `make train`).

## 1. Protocol

- Split: train 215,258 / validation 46,127 / test 46,126, stratified, seed 42.
- Identical feature layout and identical preprocessing contract for every candidate; only the pipeline flavour differs (`tree` keeps NaNs and ordinal codes, `linear` imputes, one-hot encodes and scales).
- Class weighting: **none - handled at the threshold instead (ADR-018)**.
- Every preprocessing statistic is fitted inside the pipeline on the training split alone, so there is no pre-split leakage of the kind V0 had.

## 2. Results

| Model | Val ROC-AUC | Val 95% CI | Test ROC-AUC | Val PR-AUC | Brier | Calib. bias | KS | Fit (s) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **lightgbm** | 0.786576 | [0.7789, 0.7942] | 0.785439 | 0.282174 | 0.065903 | -0.001364 | 0.4400 | 36.6 |
| xgboost | 0.785418 | [0.7776, 0.7930] | 0.785701 | 0.280161 | 0.065953 | -0.002108 | 0.4310 | 51.5 |
| catboost | 0.781655 | [0.7741, 0.7889] | 0.779308 | 0.275636 | 0.066256 | -0.000880 | 0.4266 | 43.4 |
| logistic_regression | 0.772810 | [0.7653, 0.7806] | 0.770227 | 0.261357 | 0.066921 | -0.000413 | 0.4140 | 131.5 |
| random_forest | 0.763720 | [0.7563, 0.7716] | 0.760847 | 0.251065 | 0.067972 | -0.000227 | 0.3873 | 87.0 |
| decision_tree | 0.727223 | [0.7190, 0.7357] | 0.728910 | 0.200102 | 0.069952 | -0.000326 | 0.3447 | 26.7 |
| dummy_prior | 0.500000 | [0.5000, 0.5000] | 0.500000 | 0.080734 | 0.074216 | -0.000003 | 0.0000 | 4.6 |

## 3. Selection

**Champion: `lightgbm`**

- Rule (fixed before the numbers were read): highest validation ROC-AUC; a challenger counts as tied only when the paired bootstrap CI of the AUC difference contains zero; ties then broken by calibration bias, inference latency, artefact size.
- Highest validation ROC-AUC: `lightgbm`.
- Statistically tied with the leader (paired bootstrap CI of the AUC difference contains zero): `lightgbm`, `xgboost`.
- validation split only - the test split played no part.

A tie on discrimination is broken on calibration and cost, not on a third decimal place of AUC.

### Paired comparisons against the leader

Each row resamples both models on identical rows, so the shared sampling noise cancels. Comparing two independent CIs instead would call a 0.014 AUC gap a tie, because each interval is about +/-0.008 wide on 46,000 rows.

| Challenger | AUC difference | 95% CI | Significant |
| --- | ---: | :---: | :---: |
| `xgboost` | +0.001158 | [-0.0008, +0.0032] | no (tied) |
| `catboost` | +0.004921 | [+0.0027, +0.0073] | yes |
| `logistic_regression` | +0.013765 | [+0.0103, +0.0174] | yes |
| `random_forest` | +0.022855 | [+0.0194, +0.0263] | yes |
| `decision_tree` | +0.059353 | [+0.0541, +0.0653] | yes |
| `dummy_prior` | +0.286576 | [+0.2789, +0.2942] | yes |

## 4. Overfitting and cost

| Model | Train ROC-AUC | Val ROC-AUC | Gap | Inference (rows/s) | Artefact |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 0.863143 | 0.786576 | +0.076567 | 27,011 | 1.4 MB |
| xgboost | 0.888644 | 0.785418 | +0.103226 | 27,229 | 1.7 MB |
| catboost | 0.798836 | 0.781655 | +0.017181 | 51,581 | 0.5 MB |
| logistic_regression | 0.774842 | 0.772810 | +0.002032 | 42,649 | 0.1 MB |
| random_forest | 0.834101 | 0.763720 | +0.070381 | 31,012 | 33.0 MB |
| decision_tree | 0.755176 | 0.727223 | +0.027953 | 47,457 | 0.1 MB |
| dummy_prior | 0.500000 | 0.500000 | +0.000000 | 58,524 | 0.0 MB |

## 5. Calibration status

The `Calib. bias` column is `mean(score) - observed event rate` on validation. These models are unweighted, so the bias is already small - unlike the V0 champion, whose bias was **+0.311**. Phase 9 still runs a formal calibration comparison before any score is called a probability.

## 6. Why each candidate is in the field

| Model | Rationale |
| --- | --- |
| `catboost` | ordered boosting; historically well calibrated out of the box |
| `decision_tree` | single-tree reference; shows how much of the lift is ensembling |
| `dummy_prior` | the floor. Predicts the base rate for everyone: ROC-AUC 0.5 by construction, but a *better* Brier score than a badly calibrated model - which is exactly why Brier alone never selects a champion |
| `lightgbm` | the V0 champion's family, retrained without class weighting on the full relational feature set - the direct before/after comparison |
| `logistic_regression` | the interpretable linear reference and the closest ML analogue of a scorecard; needs imputation, one-hot encoding and scaling |
| `random_forest` | bagged trees; strong out of the box but produces the largest artefact |
| `xgboost` | gradient boosting reference implementation; native NaN handling |

## 7. Artefacts

Each artefact is a complete pipeline (column alignment -> preprocessing -> estimator), so it scores a raw gold-schema applicant frame directly.

| Model | SHA-256 |
| --- | --- |
| `lightgbm` | `43df9e05e0ab6521f5948c001282fc5eb2f515cf212fe94248b1501104ac07eb` |
| `xgboost` | `86bc5a1f6eb68f1a7f17dc976630ea0add3f4396ad0b00dc032a7e6bcb38ac2d` |
| `catboost` | `545fa44941454c10df60fd777685cce59697138fd1291e6ef6acb2eb838353a6` |
| `logistic_regression` | `6c3e831a0a49855f1b0e96fd31b6768a63bed7b621f96b0c3982cb56873b5c4f` |
| `random_forest` | `06c83de14847bbbf784655a8b5b3da4f2ab7c6e1d253016f2315573fb275e90f` |
| `decision_tree` | `eb65e087c28ceabdbe5a1e419cfdf387bccdc84908fbbc9d02fba16fd7cb4cc9` |
| `dummy_prior` | `111dc9cd17b5031cb88011256f6625d5332ffab3b883e06dfb88759c982ce7ae` |

_Machine-readable version: `reports/models/benchmark.json`._
