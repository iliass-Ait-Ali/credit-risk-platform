# Traditional Credit Scorecard

Generated: `2026-10-05T07:53:54+00:00` | runtime: 12.8s
Selected **15** of 229 candidate features.

Regenerate with `python scripts/train_scorecard.py` (or `make scorecard`).

## 1. Method

```
binning -> WoE -> IV -> filtering -> logistic regression -> log odds -> points
```

For a bin *i* with `good_i` non-events and `bad_i` events:

```
WoE_i = ln( (good_i / Good) / (bad_i / Bad) )
IV    = sum_i ( good_i/Good - bad_i/Bad ) * WoE_i
```

Sign convention: **positive WoE means lower risk**. Laplace smoothing of 0.5 keeps an all-good or all-bad bin from producing an infinite WoE. Missing values get their own bin rather than being imputed - in credit data a missing bureau field is itself informative. Undersized bins are *merged* into a neighbour, never dropped, so no value can fall into a gap and silently receive a neutral weight.

### Point scaling

```
factor = PDO / ln(2)          = 28.853901
offset = base_score - factor * ln(base_odds) = 487.122876
score  = offset + factor * ln(good:bad odds)
```

With base score **600** at base odds **50:1** and **PDO 20**, every 20 points doubles the good:bad odds - by construction, not by approximation.

## 2. Selected features

| Feature | IV | Coefficient | Points per WoE unit |
| --- | ---: | ---: | ---: |
| `EXT_SOURCE_MEAN` | 0.6067 | -0.708135 | +20.43 |
| `EXT_SOURCE_3` | 0.3270 | -0.207623 | +5.99 |
| `EXT_SOURCE_1` | 0.1535 | -0.134703 | +3.89 |
| `CREDIT_TERM` | 0.1465 | -0.493521 | +14.24 |
| `EMPLOYED_YEARS` | 0.1118 | -0.370187 | +10.68 |
| `BUREAU_DEBT_CREDIT_RATIO` | 0.0943 | -0.270581 | +7.81 |
| `BUREAU_RECENT_12M_COUNT` | 0.0833 | -0.125025 | +3.61 |
| `BUREAU_ACTIVE_RATIO` | 0.0831 | -0.106224 | +3.06 |
| `BUREAU_DAYS_CREDIT_MIN` | 0.0788 | -0.069867 | +2.02 |
| `DOWN_PAYMENT_RATIO` | 0.0750 | -0.533763 | +15.40 |
| `OCCUPATION_TYPE` | 0.0739 | -0.476180 | +13.74 |
| `CC_RECENT_12M_UTILISATION_MEAN` | 0.0723 | -0.474063 | +13.68 |
| `PREV_REFUSAL_RATE` | 0.0702 | -0.352219 | +10.16 |
| `INST_RECENT_12M_LATE_COUNT` | 0.0627 | -0.485552 | +14.01 |
| `PREV_APPROVAL_RATE` | 0.0624 | -0.207812 | +6.00 |

Intercept: `-2.433012` (log-odds of the event).

Selection kept features with IV >= 0.02 and dropped any candidate correlating above 0.7 with an already-selected feature: two near-duplicate rows make a scorecard unstable and impossible to explain coherently.

## 3. Performance

| Split | ROC-AUC | PR-AUC | Brier | KS | Mean points |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 0.748596 | 0.223655 | 0.068614 | 0.3722 | 567.6 |
| validation | 0.749485 | 0.226360 | 0.068568 | 0.3738 | 567.7 |
| test | 0.748590 | 0.225449 | 0.068567 | 0.3736 | 567.5 |

### Versus the ML champion

| Model | Val ROC-AUC | Test ROC-AUC | Interpretability |
| --- | ---: | ---: | --- |
| `lightgbm` | 0.782481 | 0.780722 | post-hoc (SHAP) |
| scorecard | 0.749485 | 0.748590 | intrinsic - the explanation *is* the model |

The ML champion leads by **+0.032132** ROC-AUC on test. That gap is the honest price of intrinsic interpretability on this dataset; it is not an argument that either family is superior in general. A lender that must explain every decline in a regulator-defensible way may rationally pay it.

## 4. Score distribution (test)

| Statistic | Points |
| --- | ---: |
| min | 466.2 |
| 5th percentile | 520.2 |
| median | 569.7 |
| mean | 567.5 |
| 95th percentile | 608.2 |
| max | 636.0 |

![score distribution](score_distribution.png)

## 5. Worked example

The highest-risk applicant in the test split, decomposed into point contributions. Negative points push the score down (higher risk):

| Feature | Value | Bin | WoE | Points |
| --- | --- | --- | ---: | ---: |
| `EXT_SOURCE_MEAN` | 0.09584 | [-inf, 0.304) | -1.2226 | -24.98 |
| `CC_RECENT_12M_UTILISATION_MEAN` | 0.8603 | [0.7427, 0.9154) | -0.7544 | -10.32 |
| `CREDIT_TERM` | 0.04884 | [0.04538, 0.05) | -0.6431 | -9.16 |
| `DOWN_PAYMENT_RATIO` | -0.4224 | [-inf, -0.2772) | -0.5186 | -7.99 |
| `INST_RECENT_12M_LATE_COUNT` | 3 | [2, inf) | -0.5214 | -7.30 |
| `EXT_SOURCE_3` | 0.1285 | [-inf, 0.2289) | -1.0443 | -6.26 |
| `PREV_REFUSAL_RATE` | 0.6364 | [0.4, inf) | -0.5967 | -6.06 |
| `OCCUPATION_TYPE` | Drivers | Drivers | -0.3638 | -5.00 |
| `BUREAU_DEBT_CREDIT_RATIO` | 0.8161 | [0.7329, inf) | -0.5651 | -4.41 |
| `EMPLOYED_YEARS` | 2.261 | [1.692, 2.522) | -0.3568 | -3.81 |
| `PREV_APPROVAL_RATE` | 0.1818 | [-inf, 0.3571) | -0.5363 | -3.22 |
| `BUREAU_ACTIVE_RATIO` | 1 | [0.6667, inf) | -0.3345 | -1.03 |
| `BUREAU_DAYS_CREDIT_MIN` | -433 | [-501, inf) | -0.4858 | -0.98 |
| `BUREAU_RECENT_12M_COUNT` | 2 | [2, 3) | -0.1234 | -0.45 |
| `EXT_SOURCE_1` | nan | MISSING | -0.0536 | -0.21 |

This is the property that keeps scorecards alive in regulated lending: the explanation is not a post-hoc approximation of the model, it *is* the model, and a reviewer can reproduce it from the published WoE table and coefficients with a calculator.

## 6. Artefacts

- `artifacts/models/scorecard.joblib` - SHA-256 `17336febc77bd1128df9a2b1cc795a1dc8ce6d90aa9c26bb5d2adad554c9535f`
- `reports/scorecard/iv_table.csv` - information value for every candidate
- `reports/scorecard/woe_bins.csv` - every bin of every selected feature
- `reports/scorecard/coefficients.csv` - fitted coefficients and point weights
