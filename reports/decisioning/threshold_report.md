# Threshold & Cost Lab

Generated: `2026-08-19T19:10:29+00:00` | model: `lightgbm_calibrated.joblib` | runtime: 5.6s
Chosen review threshold: **0.0830** | policy: `policy-v1`

> **SIMULATED ECONOMICS.** The cost matrix below is invented and configurable. It demonstrates a method; it is not this or any lender's real cost structure, and no figure here is a real monetary amount.

Regenerate with `python scripts/threshold_lab.py` (or `make threshold`).

## 1. Why 0.50 had to go

V0 used 0.50 because it is scikit-learn's default. Once the score is a genuine calibrated probability of an event with an 8% base rate, 0.50 means "more likely than not to default" - a bar almost nobody clears.

| | Threshold | Recall | Flag rate | Cost per applicant |
| --- | ---: | ---: | ---: | ---: |
| default (V0) | 0.5000 | 0.0411 | 0.0057 | 0.776552 |
| cost-optimal | 0.0830 | 0.7017 | 0.2983 | 0.482494 |

Moving from 0.50 to 0.0830 reduces the simulated expected cost by **37.9%**.

## 2. The cost assumption

| Outcome | Simulated cost |
| --- | ---: |
| false negative (accepted, then payment difficulty) | 10.0 |
| false positive (refused, would have repaid) | 1.0 |
| true positive / true negative | 0.0 / 0.0 |

Ratio: a missed default is assumed **10x** worse than a lost good customer. That single assumption drives the entire result, which is why §4 shows how the answer moves when it changes.

## 3. Simulated policy

`policy-v1` - review at **0.0830**, decline at **0.1660**.

| Band | Upper bound (exclusive) | Simulated action | Meaning |
| --- | ---: | --- | --- |
| LOW | 0.0415 | `ACCEPT` | well inside appetite |
| MEDIUM | 0.0830 | `ACCEPT` | inside appetite, monitored |
| HIGH | 0.1660 | `MANUAL_REVIEW` | routed to a human analyst |
| VERY_HIGH | ∞ | `DECLINE` | outside simulated appetite |

| Split | ACCEPT | MANUAL_REVIEW | DECLINE |
| --- | ---: | ---: | ---: |
| validation | 70.2% | 17.5% | 12.3% |
| test | 69.9% | 17.5% | 12.6% |

The model and the policy are separate objects: the model emits a probability, the policy maps it to a band and a simulated action. Changing appetite means shipping a new policy version, not retraining.

## 4. Sensitivity to the cost ratio

The honest way to present a threshold derived from an invented cost matrix: show that the method is sound and that the answer depends on an assumption this dataset cannot supply.

| FN:FP ratio | Optimal threshold | Recall | Precision | Flag rate | Cost/applicant |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.3150 | 0.1708 | 0.4162 | 0.0331 | 0.153229 |
| 5 | 0.1610 | 0.4428 | 0.2763 | 0.1294 | 0.318555 |
| 10 | 0.0830 | 0.7017 | 0.1899 | 0.2983 | 0.482494 |
| 20 | 0.0490 | 0.8426 | 0.1421 | 0.4787 | 0.664773 |
| 50 | 0.0230 | 0.9632 | 0.1013 | 0.7677 | 0.838446 |

## 5. Held-out confirmation

Applying the validation-chosen threshold 0.0830 to the test split once:

| Metric | Test |
| --- | ---: |
| recall | 0.6981 |
| precision | 0.1872 |
| flag rate | 0.3010 |
| cost per applicant | 0.488315 |
| confusion TN/FP/FN/TP | 31,119 / 11,284 / 1,124 / 2,599 |

The threshold was chosen on validation and applied unchanged to test; the test split played no part in choosing it.

## 6. Artefacts

- Policy: `artifacts\policy\policy-v1.json` (versioned, loadable by the API)
- Sweep: `reports/decisioning/threshold_sweep.csv` (every 5th threshold)
- Sensitivity: `reports/decisioning/sensitivity.csv`

![threshold curves](threshold_curves.png)
