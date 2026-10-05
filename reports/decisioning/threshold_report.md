# Threshold & Cost Lab

Generated: `2026-10-04T02:46:59+00:00` | model: `lightgbm_calibrated.joblib` | runtime: 7.0s
Chosen review threshold: **0.0970** | policy: `policy-v1`

> **SIMULATED ECONOMICS.** The cost matrix below is invented and configurable. It demonstrates a method; it is not this or any lender's real cost structure, and no figure here is a real monetary amount.

Regenerate with `python scripts/threshold_lab.py` (or `make threshold`).

## 1. Why 0.50 had to go

V0 used 0.50 because it is scikit-learn's default. Once the score is a genuine calibrated probability of an event with an 8% base rate, 0.50 means "more likely than not to default" - a bar almost nobody clears.

| | Threshold | Recall | Flag rate | Cost per applicant |
| --- | ---: | ---: | ---: | ---: |
| default (V0) | 0.5000 | 0.0397 | 0.0054 | 0.777484 |
| cost-optimal | 0.0970 | 0.6356 | 0.2522 | 0.495090 |

Moving from 0.50 to 0.0970 reduces the simulated expected cost by **36.3%**.

## 2. The cost assumption

| Outcome | Simulated cost |
| --- | ---: |
| false negative (accepted, then payment difficulty) | 10.0 |
| false positive (refused, would have repaid) | 1.0 |
| true positive / true negative | 0.0 / 0.0 |

Ratio: a missed default is assumed **10x** worse than a lost good customer. That single assumption drives the entire result, which is why §4 shows how the answer moves when it changes.

## 3. Simulated policy

`policy-v1` - review at **0.0970**, decline at **0.1940**.

| Band | Upper bound (exclusive) | Simulated action | Meaning |
| --- | ---: | --- | --- |
| LOW | 0.0485 | `ACCEPT` | well inside appetite |
| MEDIUM | 0.0970 | `ACCEPT` | inside appetite, monitored |
| HIGH | 0.1940 | `MANUAL_REVIEW` | routed to a human analyst |
| VERY_HIGH | ∞ | `DECLINE` | outside simulated appetite |

| Split | ACCEPT | MANUAL_REVIEW | DECLINE |
| --- | ---: | ---: | ---: |
| validation | 74.8% | 15.7% | 9.5% |
| test | 74.4% | 16.0% | 9.6% |

The model and the policy are separate objects: the model emits a probability, the policy maps it to a band and a simulated action. Changing appetite means shipping a new policy version, not retraining.

## 4. Sensitivity to the cost ratio

The honest way to present a threshold derived from an invented cost matrix: show that the method is sound and that the answer depends on an assumption this dataset cannot supply.

| FN:FP ratio | Optimal threshold | Recall | Precision | Flag rate | Cost/applicant |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.3540 | 0.1246 | 0.4479 | 0.0225 | 0.153749 |
| 5 | 0.1530 | 0.4552 | 0.2646 | 0.1389 | 0.322046 |
| 10 | 0.0970 | 0.6356 | 0.2035 | 0.2522 | 0.495090 |
| 20 | 0.0480 | 0.8472 | 0.1398 | 0.4893 | 0.667570 |
| 50 | 0.0190 | 0.9758 | 0.0945 | 0.8334 | 0.852147 |

## 5. Held-out confirmation

Applying the validation-chosen threshold 0.0970 to the test split once:

| Metric | Test |
| --- | ---: |
| recall | 0.6417 |
| precision | 0.2026 |
| flag rate | 0.2556 |
| cost per applicant | 0.493019 |
| confusion TN/FP/FN/TP | 33,002 / 9,401 / 1,334 / 2,389 |

The threshold was chosen on validation and applied unchanged to test; the test split played no part in choosing it.

## 6. Artefacts

- Policy: `artifacts\policy\policy-v1.json` (versioned, loadable by the API)
- Sweep: `reports/decisioning/threshold_sweep.csv` (every 5th threshold)
- Sensitivity: `reports/decisioning/sensitivity.csv`

![threshold curves](threshold_curves.png)
