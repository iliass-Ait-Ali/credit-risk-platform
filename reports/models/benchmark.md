# Champion / Challenger Benchmark

Generated: `2026-10-04T02:45:45+00:00` | runtime: 81.6s | mode: `full`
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
| **lightgbm** | 0.782481 | [0.7747, 0.7900] | 0.780722 | 0.275151 | 0.066239 | -0.001339 | 0.4268 | 44.6 |

## 3. Selection

**Champion: `lightgbm`**

- Rule (fixed before the numbers were read): single explicitly requested restricted candidate.
- Highest validation ROC-AUC: `lightgbm`.
- Statistically tied with the leader (paired bootstrap CI of the AUC difference contains zero): `lightgbm`.
- validation split only - the test split played no part.

A tie on discrimination is broken on calibration and cost, not on a third decimal place of AUC.

### Paired comparisons against the leader

Each row resamples both models on identical rows, so the shared sampling noise cancels. Comparing two independent CIs instead would call a 0.014 AUC gap a tie, because each interval is about +/-0.008 wide on 46,000 rows.

| Challenger | AUC difference | 95% CI | Significant |
| --- | ---: | :---: | :---: |

## 4. Overfitting and cost

| Model | Train ROC-AUC | Val ROC-AUC | Gap | Inference (rows/s) | Artefact |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 0.861903 | 0.782481 | +0.079422 | 27,695 | 1.4 MB |

## 5. Calibration status

The `Calib. bias` column is `mean(score) - observed event rate` on validation. These models are unweighted, so the bias is already small - unlike the V0 champion, whose bias was **+0.311**. Phase 9 still runs a formal calibration comparison before any score is called a probability.

## 6. Why each candidate is in the field

| Model | Rationale |
| --- | --- |
| `lightgbm` | the V0 champion's family, retrained without class weighting on the full relational feature set - the direct before/after comparison |

## 7. Artefacts

Each artefact is a complete pipeline (column alignment -> preprocessing -> estimator), so it scores a raw gold-schema applicant frame directly.

| Model | SHA-256 |
| --- | --- |
| `lightgbm` | `34cc075c2c01bd647f72baf176fc502279daaa86006fc6086e7483b8934fe80f` |

_Machine-readable version: `reports/models/benchmark.json`._
