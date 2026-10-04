# Explainability

Generated: `2026-08-19T19:11:03+00:00` | model: `lightgbm` | SHAP sample: 3,000 test applicants

Regenerate with `python scripts/explain_and_fairness.py` (or `make explain`).

## 1. How reason codes are produced

Every phrase is a **template attached to a feature**, selected by the sign of that applicant's own SHAP contribution. Nothing is generated: no language model is involved anywhere in this path. A feature without a template produces a mechanical sentence naming the feature rather than an invented rationale.

- Template coverage: **76 of 233** model features (32.6%).
- Determinism check (same applicant scored twice yields identical codes): **PASS**.
- Attributes suppressed from *reasons* even when the model uses them: `AGE_YEARS`, `CNT_CHILDREN`, `CODE_GENDER`, `DAYS_BIRTH`, `NAME_FAMILY_STATUS`. Naming these in a decline rationale is a legal and ethical problem regardless of their statistical contribution; suppressing the phrase does not remove the feature from the model, and that distinction is deliberate and recorded in `KNOWN_LIMITATIONS.md`.

## 2. Global importance

| Rank | Feature | Mean \|SHAP\| | Mean SHAP |
| ---: | --- | ---: | ---: |
| 1 | `EXT_SOURCE_MEAN` | 0.422773 | +0.004501 |
| 2 | `CODE_GENDER` | 0.115283 | +0.000936 |
| 3 | `PREV_CNT_PAYMENT_MEAN` | 0.107300 | -0.002348 |
| 4 | `CREDIT_TERM` | 0.099220 | +0.006135 |
| 5 | `NAME_EDUCATION_TYPE` | 0.089707 | -0.002716 |
| 6 | `AMT_ANNUITY` | 0.072453 | -0.001011 |
| 7 | `OWN_CAR_AGE` | 0.069246 | +0.002153 |
| 8 | `INST_AMT_PAYMENT_SUM` | 0.067554 | -0.001728 |
| 9 | `BUREAU_DEBT_CREDIT_RATIO` | 0.062721 | -0.001485 |
| 10 | `EMPLOYED_YEARS` | 0.062036 | +0.002207 |
| 11 | `EXT_SOURCE_MAX` | 0.061068 | +0.014022 |
| 12 | `EXT_SOURCE_1` | 0.061065 | +0.007605 |
| 13 | `CREDIT_GOODS_RATIO` | 0.058952 | -0.001507 |
| 14 | `INST_RECENT_12M_LATE_COUNT` | 0.057693 | -0.002010 |
| 15 | `EXT_SOURCE_MIN` | 0.055011 | +0.001928 |
| 16 | `INST_LATE_RATIO` | 0.054791 | +0.002436 |
| 17 | `PREV_AMT_ANNUITY_MEAN` | 0.054132 | -0.010824 |
| 18 | `PREV_CREDIT_APPLICATION_RATIO` | 0.053437 | -0.001408 |
| 19 | `POS_ACTIVE_MONTHS` | 0.048943 | +0.005134 |
| 20 | `PREV_REFUSAL_RATE` | 0.045576 | -0.001831 |

![global importance](shap_summary.png)

## 3. Worked local explanations

### Highest-risk applicant in the sample

Calibrated probability of payment difficulty: **0.7740**

| Direction | Reason | Feature | SHAP |
| --- | --- | --- | ---: |
| raises | Weak external credit score | `EXT_SOURCE_MEAN` | +1.3475 |
| raises | PREV_CNT_PAYMENT_MEAN raises the score | `PREV_CNT_PAYMENT_MEAN` | +0.3156 |
| raises | Weak worst-case external score | `EXT_SOURCE_MIN` | +0.2849 |
| raises | Credit exceeds the goods value | `CREDIT_GOODS_RATIO` | +0.2474 |
| raises | Weak best-case external score | `EXT_SOURCE_MAX` | +0.2453 |
| lowers | PREV_AMT_ANNUITY_MEAN lowers the score | `PREV_AMT_ANNUITY_MEAN` | -0.0603 |
| lowers | INST_AMT_PAYMENT_SUM lowers the score | `INST_AMT_PAYMENT_SUM` | -0.0475 |
| lowers | No recent late payments | `INST_RECENT_12M_LATE_COUNT` | -0.0357 |
| lowers | Consistently punctual instalments | `INST_LATE_RATIO` | -0.0263 |
| lowers | Comfortable repayment burden | `ANNUITY_INCOME_RATIO` | -0.0220 |

### Median-risk applicant

Calibrated probability of payment difficulty: **0.0468**

| Direction | Reason | Feature | SHAP |
| --- | --- | --- | ---: |
| raises | PREV_CNT_PAYMENT_MEAN raises the score | `PREV_CNT_PAYMENT_MEAN` | +0.1091 |
| raises | Granted far less than requested | `PREV_CREDIT_APPLICATION_RATIO` | +0.1012 |
| raises | Credit exceeds the goods value | `CREDIT_GOODS_RATIO` | +0.0932 |
| raises | Frequent late instalments | `INST_LATE_RATIO` | +0.0690 |
| raises | CC_DRAWINGS_TOTAL_SUM raises the score | `CC_DRAWINGS_TOTAL_SUM` | +0.0657 |
| lowers | OWN_CAR_AGE lowers the score | `OWN_CAR_AGE` | -0.1567 |
| lowers | POS_ACTIVE_MONTHS lowers the score | `POS_ACTIVE_MONTHS` | -0.1239 |
| lowers | Instalment load spread over a long term | `CREDIT_TERM` | -0.0875 |
| lowers | Lower-risk region rating | `REGION_RATING_CLIENT_W_CITY` | -0.0852 |
| lowers | Low outstanding external debt | `BUREAU_DEBT_CREDIT_RATIO` | -0.0738 |

### Lowest-risk applicant

Calibrated probability of payment difficulty: **0.0022**

| Direction | Reason | Feature | SHAP |
| --- | --- | --- | ---: |
| raises | High outstanding external debt | `BUREAU_DEBT_CREDIT_RATIO` | +0.1490 |
| raises | Large external debt balance | `BUREAU_AMT_DEBT_TOTAL` | +0.0562 |
| raises | POS_ACTIVE_MONTHS raises the score | `POS_ACTIVE_MONTHS` | +0.0557 |
| raises | Weak external score (source 1) | `EXT_SOURCE_1` | +0.0519 |
| raises | Habitual underpayment | `INST_PAYMENT_RATIO_MEAN` | +0.0468 |
| lowers | Strong external credit score | `EXT_SOURCE_MEAN` | -0.6462 |
| lowers | BUREAU_AMT_CREDIT_SUM_MAX lowers the score | `BUREAU_AMT_CREDIT_SUM_MAX` | -0.4697 |
| lowers | Instalment load spread over a long term | `CREDIT_TERM` | -0.4443 |
| lowers | Strong external score (source 2) | `EXT_SOURCE_2` | -0.3656 |
| lowers | Higher education | `NAME_EDUCATION_TYPE` | -0.2366 |

## 4. Limitations

- SHAP explains the **raw** model output. The calibrator on top is monotonic, so the contributions explain the ranking exactly and the probability monotonically, but they do not decompose the calibrated probability additively.
- SHAP values are attributions, **not causal effects**. "Reducing this feature would lower the risk by X" does not follow from anything on this page.
- The strongest drivers are the `EXT_SOURCE_*` scores, whose construction is undocumented. The platform can say *that* they dominate; it cannot say what they measure. That is a real explainability ceiling, not a presentation problem.
