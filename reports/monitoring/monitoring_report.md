# Monitoring

Generated: `2026-08-19T19:13:31+00:00` | model: `lightgbm` | runtime: 23.5s | status: **PASS**

Regenerate with `python scripts/monitoring.py` (or `make monitor`).

## 1. Two different things, kept separate

| | What it is | Status here |
| --- | --- | --- |
| **Held-out evaluation** | the model measured on real data it never saw | genuine |
| **Operational monitoring** | drift measured on live production traffic | **does not exist** - this platform has no production traffic |

Section 2 is the first. Section 3 is a *simulation* of the second, built from deliberate perturbations, and every row of it is labelled as such. No number in this project represents observed production drift, because none was observed.

## 2. Held-out evaluation (train as reference, test as current)

- Score PSI: **0.0003** (STABLE) - as expected, the test split is drawn from the same population as train, so a stable reading here is a sanity check on the statistic itself rather than news.
- Test ROC-AUC **0.785439**, Brier **0.065997**, calibration bias **-0.000339**.
- Schema intact: **True**.

| Feature | PSI | Verdict | Reference mean | Current mean |
| --- | ---: | :---: | ---: | ---: |
| `CC_UTILISATION_MEAN` | 0.0007 | STABLE | 0.3257 | 0.3302 |
| `BUREAU_COUNT` | 0.0004 | STABLE | 5.5533 | 5.5896 |
| `AMT_INCOME_TOTAL` | 0.0004 | STABLE | 168899.3985 | 167891.6802 |
| `EXT_SOURCE_1` | 0.0004 | STABLE | 0.5026 | 0.5007 |
| `AMT_ANNUITY` | 0.0004 | STABLE | 27123.2110 | 27041.1075 |
| `EMPLOYED_YEARS` | 0.0003 | STABLE | 6.5306 | 6.5035 |
| `AGE_YEARS` | 0.0002 | STABLE | 43.8968 | 43.9148 |
| `EXT_SOURCE_2` | 0.0002 | STABLE | 0.5144 | 0.5135 |

PSI bins are fixed on the **reference** quantiles. Recomputing bins per period would let them move with the drift and hide exactly what they exist to catch.

## 3. Drift simulation

> **DRIFT SIMULATION - synthetic perturbation, not observed production drift**

Five deliberate perturbations are injected into the held-out split. The point is not that drift occurred - it did not - but that the monitoring *would* catch it if it did.

| Perturbation | What it simulates | Worst numeric | Numeric PSI | Categorical PSI | Detected |
| --- | --- | --- | ---: | ---: | :---: |
| `income_shock` | all declared incomes fall 30% (recession-like) | `AMT_INCOME_TOTAL` | 0.8127 | 0.0003 | yes |
| `credit_inflation` | requested credit amounts rise 40% | `AMT_CREDIT` | 0.4149 | 0.0003 | yes |
| `missingness_surge` | an upstream feed fails: 35% of external scores go missing | `CC_UTILISATION_MEAN` | 0.0007 | 0.0003 | yes |
| `external_score_degradation` | the external bureau recalibrates and every score drops 0.15 | `EXT_SOURCE_2` | 2.4744 | 0.0003 | yes |
| `population_mix_change` | 30% of applicants reclassified to the lowest education band | `CC_UTILISATION_MEAN` | 0.0007 | 1.0516 | yes |

All perturbations detected: **True**.

### What each was expected to trip

- `income_shock`: income PSI major; derived ratios and score distribution shift
- `credit_inflation`: credit PSI major; affordability ratios worsen; scores rise
- `missingness_surge`: missingness delta detected without any distribution shift in the values
- `external_score_degradation`: the strongest driver shifts; score drift should be the largest of all
- `population_mix_change`: categorical mix change; modest score drift

## 4. What is not monitored, and why

- **Performance drift** needs labels, and labels arrive months after the decision. In production that delay is the fundamental problem of credit-risk monitoring; here there is no production at all.
- **Service health** (request volume, latency, error rate) belongs to a running deployment. The API exposes `/health` and `/ready`; no real traffic has ever hit them.
- **Fairness drift** is computed in the fairness phase on held-out data; tracking it over time would require time, which this dataset does not have.
