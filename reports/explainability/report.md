# Explainability

Generated: `2026-10-23T15:07:14+00:00` | model: `lightgbm` | SHAP sample: 5,000 test applicants

Regenerate with `python scripts/explain_and_fairness.py` (or `make explain`).

## 1. How reason codes are produced

Every phrase is a **template attached to a feature**, selected by the sign of that applicant's own SHAP contribution. Nothing is generated: no language model is involved anywhere in this path. A feature without a template produces a mechanical sentence naming the feature rather than an invented rationale.

- Template coverage: **72 of 229** model features (31.4%).
- Cumulative mean absolute SHAP importance covered by templates: **75.4%** (target: 90%).
- Determinism check (same applicant scored twice yields identical codes): **PASS**.
- Attributes suppressed from *reasons* even when the model uses them: `AGE_YEARS`, `CNT_CHILDREN`, `CODE_GENDER`, `DAYS_BIRTH`, `NAME_FAMILY_STATUS`. Naming these in a decline rationale is a legal and ethical problem regardless of their statistical contribution; suppressing the phrase does not remove the feature from the model, and that distinction is deliberate and recorded in `KNOWN_LIMITATIONS.md`.

## 2. Global importance

| Rank | Feature | Mean \|SHAP\| | Mean SHAP |
| ---: | --- | ---: | ---: |
| 1 | `EXT_SOURCE_MEAN` | 0.426484 | +0.009262 |
| 2 | `CREDIT_TERM` | 0.106578 | +0.003803 |
| 3 | `PREV_CNT_PAYMENT_MEAN` | 0.101923 | -0.001176 |
| 4 | `NAME_EDUCATION_TYPE` | 0.094173 | -0.002985 |
| 5 | `AMT_ANNUITY` | 0.087269 | -0.002991 |
| 6 | `EMPLOYED_YEARS` | 0.079590 | +0.001483 |
| 7 | `EXT_SOURCE_1` | 0.068854 | +0.004593 |
| 8 | `EXT_SOURCE_MIN` | 0.063172 | +0.003417 |
| 9 | `PREV_AMT_ANNUITY_MEAN` | 0.062413 | -0.010345 |
| 10 | `BUREAU_DEBT_CREDIT_RATIO` | 0.059690 | -0.003021 |
| 11 | `INST_AMT_PAYMENT_SUM` | 0.058874 | -0.000169 |
| 12 | `DOWN_PAYMENT_RATIO` | 0.058603 | -0.001037 |
| 13 | `EXT_SOURCE_MAX` | 0.058563 | +0.007670 |
| 14 | `OWN_CAR_AGE` | 0.057159 | -0.000912 |
| 15 | `INST_LATE_RATIO` | 0.056552 | +0.000539 |
| 16 | `INST_RECENT_12M_LATE_COUNT` | 0.055702 | -0.003407 |
| 17 | `PREV_CREDIT_APPLICATION_RATIO` | 0.055033 | +0.001112 |
| 18 | `BUREAU_AMT_OVERDUE_MAX` | 0.048814 | -0.000505 |
| 19 | `OCCUPATION_TYPE` | 0.046010 | -0.000230 |
| 20 | `POS_ACTIVE_MONTHS` | 0.044618 | +0.001391 |

![global importance](shap_summary.png)

### Importance by data source

Mean \|SHAP\| summed over **all 229** model inputs (`global_importance_full.csv`), grouped by where each input comes from (`importance_groups.csv`).

| Source | Inputs | Mean \|SHAP\| | Share |
| --- | ---: | ---: | ---: |
| application_raw | 114 | 0.7959 | 24.5% |
| external_scores | 7 | 0.6839 | 21.1% |
| application_derived | 15 | 0.4288 | 13.2% |
| history_previous_application | 19 | 0.3783 | 11.7% |
| history_bureau | 23 | 0.3533 | 10.9% |
| history_installments_payments | 15 | 0.2995 | 9.2% |
| history_credit_card_balance | 16 | 0.1462 | 4.5% |
| history_pos_cash_balance | 11 | 0.1162 | 3.6% |
| history_bureau_balance | 9 | 0.0409 | 1.3% |

## 3. Worked local explanations

### Highest-risk applicant in the sample

Calibrated probability of payment difficulty: **0.7695**

| Direction | Reason | Feature | SHAP |
| --- | --- | --- | ---: |
| raises | Weak external credit score | `EXT_SOURCE_MEAN` | +0.8805 |
| raises | Weak worst-case external score | `EXT_SOURCE_MIN` | +0.3028 |
| raises | Weak external score (source 1) | `EXT_SOURCE_1` | +0.2560 |
| raises | PREV_CNT_PAYMENT_MEAN raises the score | `PREV_CNT_PAYMENT_MEAN` | +0.2293 |
| raises | Little or no down payment | `DOWN_PAYMENT_RATIO` | +0.2159 |
| lowers | Lower-risk employer type | `ORGANIZATION_TYPE` | -0.0679 |
| lowers | PREV_AMT_ANNUITY_MEAN lowers the score | `PREV_AMT_ANNUITY_MEAN` | -0.0654 |
| lowers | INST_AMT_PAYMENT_SUM lowers the score | `INST_AMT_PAYMENT_SUM` | -0.0549 |
| lowers | Lower-risk occupation | `OCCUPATION_TYPE` | -0.0464 |
| lowers | Comfortable repayment burden | `ANNUITY_INCOME_RATIO` | -0.0375 |

### Median-risk applicant

Calibrated probability of payment difficulty: **0.0467**

| Direction | Reason | Feature | SHAP |
| --- | --- | --- | ---: |
| raises | BUREAU_DAYS_CREDIT_MAX raises the score | `BUREAU_DAYS_CREDIT_MAX` | +0.2471 |
| raises | Higher-risk region rating | `REGION_RATING_CLIENT_W_CITY` | +0.1070 |
| raises | Granted far less than requested | `PREV_CREDIT_APPLICATION_RATIO` | +0.0776 |
| raises | BUREAU_RECENT_24M_COUNT raises the score | `BUREAU_RECENT_24M_COUNT` | +0.0770 |
| raises | High annuity commitment | `AMT_ANNUITY` | +0.0725 |
| lowers | Strong external score (source 1) | `EXT_SOURCE_1` | -0.1366 |
| lowers | Strong external credit score | `EXT_SOURCE_MEAN` | -0.1225 |
| lowers | PREV_CNT_PAYMENT_MEAN lowers the score | `PREV_CNT_PAYMENT_MEAN` | -0.1003 |
| lowers | INST_AMT_PAYMENT_SUM lowers the score | `INST_AMT_PAYMENT_SUM` | -0.0849 |
| lowers | COMMONAREA_MODE lowers the score | `COMMONAREA_MODE` | -0.0845 |

### Lowest-risk applicant

Calibrated probability of payment difficulty: **0.0028**

| Direction | Reason | Feature | SHAP |
| --- | --- | --- | ---: |
| raises | PREV_CNT_PAYMENT_MEAN raises the score | `PREV_CNT_PAYMENT_MEAN` | +0.2253 |
| raises | High annuity commitment | `AMT_ANNUITY` | +0.0821 |
| raises | BUREAU_DURATION_MEAN raises the score | `BUREAU_DURATION_MEAN` | +0.0770 |
| raises | Low income per household member | `INCOME_PER_PERSON` | +0.0412 |
| raises | PREV_AMT_APPLICATION_MAX raises the score | `PREV_AMT_APPLICATION_MAX` | +0.0408 |
| lowers | Strong external credit score | `EXT_SOURCE_MEAN` | -0.3419 |
| lowers | Well-documented application | `DOCUMENT_COUNT` | -0.3391 |
| lowers | Strong external score (source 2) | `EXT_SOURCE_2` | -0.2253 |
| lowers | Instalment load spread over a long term | `CREDIT_TERM` | -0.2021 |
| lowers | OWN_CAR_AGE lowers the score | `OWN_CAR_AGE` | -0.1870 |

## 4. Limitations

- SHAP explains the **raw** model output. The calibrator on top is monotonic, so the contributions explain the ranking exactly and the probability monotonically, but they do not decompose the calibrated probability additively.
- SHAP values are attributions, **not causal effects**. "Reducing this feature would lower the risk by X" does not follow from anything on this page.
- The strongest drivers are the `EXT_SOURCE_*` scores, whose construction is undocumented. The platform can say *that* they dominate; it cannot say what they measure. That is a real explainability ceiling, not a presentation problem.
