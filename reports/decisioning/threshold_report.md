# Threshold & Cost Lab

Generated: `2026-10-23T15:16:05+00:00` | model: `lightgbm_calibrated.joblib` | runtime: 3.2s
Chosen review threshold: **0.0970** | policy: `policy-v1`

> **SIMULATED ECONOMICS.** The cost matrix below is invented and configurable. It demonstrates a method; it is not this or any lender's real cost structure, and no figure here is a real monetary amount.

Regenerate with `python scripts/threshold_lab.py` (or `make threshold`).

## 1. Why 0.50 had to go

V0 used 0.50 because it is scikit-learn's default. Once the score is a genuine calibrated probability of an event with an 8% base rate, 0.50 means "more likely than not to have payment difficulty" - a bar almost nobody clears.

This section compares two **binary** reject rules (flag = decline). The policy actually served has three actions and is costed separately in §5.

| | Threshold | Recall | Flag rate | Cost per applicant |
| --- | ---: | ---: | ---: | ---: |
| default (V0) | 0.5000 | 0.0397 | 0.0054 | 0.777484 |
| cost-optimal | 0.0970 | 0.6356 | 0.2522 | 0.495090 |

For the binary rule, moving from 0.50 to 0.0970 reduces the simulated expected cost by **36.3%**.

How precise is 0.0970? Re-optimising on 300 bootstrap resamples of validation gives a median of **0.086** and a 95% interval of **[0.076, 0.102]**; every threshold from 0.074 to 0.108 costs within 1% of the minimum. The cost curve is flat near its minimum, so only the first two decimals of the optimum carry information.

## 2. The cost assumption

| Outcome | Simulated cost |
| --- | ---: |
| false negative (accepted, then payment difficulty) | 10.0 |
| false positive (refused, would have repaid) | 1.0 |
| true positive / true negative | 0.0 / 0.0 |

Ratio: a missed payment-difficulty event is assumed **10x** worse than a lost good customer. That single assumption drives the entire result, which is why §4 shows how the answer moves when it changes.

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

## 5. Cost of the three-action policy that is served

§1 prices a binary reject rule. The served policy accepts, sends a middle band to a human analyst, and declines only the riskiest band - and the cost matrix alone cannot price the analyst. The review step therefore gets its own **simulated** assumptions (`configs/policy.yaml`):

| Assumption | Value |
| --- | ---: |
| analyst handling cost per file | 0.2 |
| share of reviewed payment-difficulty cases declined (catch rate) | 50% |
| share of reviewed good applicants approved (clear rate) | 90% |
| review capacity (max share of applicants) | 20% |

Both thresholds of the best pair are searched jointly on validation (every pair on a 0.001 grid up to 0.6) within the review capacity; the reporting holdout is scored afterwards and decides nothing.

| Policy | Split | Review at | Decline at | Accept | Review | Decline | Event rate in accepted | Cost/applicant |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| served `policy-v1` | validation | 0.097 | 0.194 | 74.8% | 15.7% | 9.5% | 3.93% | 0.5196 |
| served `policy-v1` | holdout | 0.097 | 0.194 | 74.4% | 16.0% | 9.6% | 3.89% | 0.5181 |
| binary rule (§1) | validation | 0.097 | 0.097 | 74.8% | 0.0% | 25.2% | 3.93% | 0.4951 |
| best within capacity | validation | 0.059 | 0.109 | 58.6% | 19.4% | 22.0% | 2.84% | 0.4760 |
| best within capacity | holdout | 0.059 | 0.109 | 58.2% | 19.4% | 22.4% | 2.81% | 0.4759 |
| best, no capacity limit | validation | 0.053 | 0.109 | 54.7% | 23.3% | 22.0% | 2.62% | 0.4757 |

Under these assumptions the served policy costs **0.5196** per applicant on validation, against **0.4951** for the binary rule and **0.4760** for the best pair within capacity (+9.2% for the served policy). The served review threshold is the binary optimum and its decline threshold a fixed multiple of it (`decline_multiplier`); neither was chosen by this search. The best pair is reported, **not served**: adopting it means shipping a new policy version.

### Sensitivity to the review assumptions

Clear rate 90% and capacity 20% held fixed.

| Handling cost | Catch rate | Best review at | Best decline at | Review share | Best cost | Served cost | Binary cost |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 30% | 0.066 | 0.098 | 12.6% | 0.4871 | 0.5495 | 0.4951 |
| 0.1 | 50% | 0.059 | 0.109 | 19.4% | 0.4566 | 0.5038 | 0.4951 |
| 0.1 | 70% | 0.066 | 0.130 | 19.9% | 0.4220 | 0.4582 | 0.4951 |
| 0.2 | 30% | 0.097 | 0.097 | 0.0% | 0.4951 | 0.5652 | 0.4951 |
| 0.2 | 50% | 0.059 | 0.109 | 19.4% | 0.4760 | 0.5196 | 0.4951 |
| 0.2 | 70% | 0.066 | 0.129 | 19.8% | 0.4420 | 0.4739 | 0.4951 |
| 0.5 | 30% | 0.097 | 0.097 | 0.0% | 0.4951 | 0.6125 | 0.4951 |
| 0.5 | 50% | 0.097 | 0.097 | 0.0% | 0.4951 | 0.5668 | 0.4951 |
| 0.5 | 70% | 0.076 | 0.098 | 7.8% | 0.4921 | 0.5212 | 0.4951 |

The served policy costs more than the plain binary rule in **7 of 9** assumption sets: a review band only pays when analysts catch enough of the cases sent to them. When review is expensive or inaccurate the best pair collapses to the binary rule (review share 0%).

## 6. Reporting-holdout confirmation

The validation-chosen threshold 0.0970 applied unchanged to the test split:

| Metric | Test |
| --- | ---: |
| recall | 0.6417 |
| precision | 0.2026 |
| flag rate | 0.2556 |
| cost per applicant | 0.493019 |
| confusion TN/FP/FN/TP | 33,002 / 9,401 / 1,334 / 2,389 |

The threshold was chosen on validation; no selection rule reads the test split. The test split is nevertheless a **reporting holdout (previously exposed)**: it has been scored many times during development, so it is not a lockbox.

## 7. Artefacts

- Policy: `artifacts/policy/policy-v1.json` (versioned, loadable by the API)
- Sweep: `reports/decisioning/threshold_sweep.csv` (every 5th threshold)
- Sensitivity: `reports/decisioning/sensitivity.csv`

![threshold curves](threshold_curves.png)
