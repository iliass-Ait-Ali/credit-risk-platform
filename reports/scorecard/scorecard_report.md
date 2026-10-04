# Traditional Credit Scorecard

Generated: `2026-08-19T19:10:47+00:00` | runtime: 12.8s
Selected **15** of 233 candidate features.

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
| `EXT_SOURCE_MEAN` | 0.6067 | -0.711226 | +20.52 |
| `EXT_SOURCE_3` | 0.3270 | -0.213932 | +6.17 |
| `EXT_SOURCE_1` | 0.1535 | -0.154091 | +4.45 |
| `CREDIT_TERM` | 0.1465 | -0.502527 | +14.50 |
| `EMPLOYED_YEARS` | 0.1118 | -0.415140 | +11.98 |
| `BUREAU_DEBT_CREDIT_RATIO` | 0.0943 | -0.273929 | +7.90 |
| `AGE_YEARS` | 0.0891 | +0.134412 | -3.88 |
| `BUREAU_RECENT_12M_COUNT` | 0.0833 | -0.130761 | +3.77 |
| `BUREAU_ACTIVE_RATIO` | 0.0831 | -0.101374 | +2.93 |
| `BUREAU_DAYS_CREDIT_MIN` | 0.0788 | -0.079798 | +2.30 |
| `DOWN_PAYMENT_RATIO` | 0.0750 | -0.533002 | +15.38 |
| `OCCUPATION_TYPE` | 0.0739 | -0.487071 | +14.05 |
| `CC_RECENT_12M_UTILISATION_MEAN` | 0.0723 | -0.484159 | +13.97 |
| `PREV_REFUSAL_RATE` | 0.0702 | -0.486770 | +14.05 |
| `INST_RECENT_12M_LATE_COUNT` | 0.0627 | -0.482957 | +13.94 |

Intercept: `-2.433064` (log-odds of the event).

Selection kept features with IV >= 0.02 and dropped any candidate correlating above 0.7 with an already-selected feature: two near-duplicate rows make a scorecard unstable and impossible to explain coherently.

## 3. Performance

| Split | ROC-AUC | PR-AUC | Brier | KS | Mean points |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 0.748669 | 0.223503 | 0.068619 | 0.3719 | 567.6 |
| validation | 0.749749 | 0.226415 | 0.068558 | 0.3748 | 567.7 |
| test | 0.748558 | 0.225784 | 0.068563 | 0.3729 | 567.5 |

### Versus the ML champion

| Model | Val ROC-AUC | Test ROC-AUC | Interpretability |
| --- | ---: | ---: | --- |
| `lightgbm` | 0.786576 | 0.785439 | post-hoc (SHAP) |
| scorecard | 0.749749 | 0.748558 | intrinsic - the explanation *is* the model |

The ML champion leads by **+0.036881** ROC-AUC on test. That gap is the honest price of intrinsic interpretability on this dataset; it is not an argument that either family is superior in general. A lender that must explain every decline in a regulator-defensible way may rationally pay it.

## 4. Score distribution (test)

| Statistic | Points |
| --- | ---: |
| min | 466.1 |
| 5th percentile | 520.2 |
| median | 569.7 |
| mean | 567.5 |
| 95th percentile | 608.2 |
| max | 636.5 |

![score distribution](score_distribution.png)

## 5. Worked example

The highest-risk applicant in the test split, decomposed into point contributions. Negative points push the score down (higher risk):

| Feature | Value | Bin | WoE | Points |
| --- | --- | --- | ---: | ---: |
| `EXT_SOURCE_MEAN` | 0.09584 | [-inf, 0.304) | -1.2226 | -25.09 |
| `CC_RECENT_12M_UTILISATION_MEAN` | 0.8603 | [0.7427, 0.9154) | -0.7544 | -10.54 |
| `CREDIT_TERM` | 0.04884 | [0.04538, 0.05) | -0.6431 | -9.32 |
| `PREV_REFUSAL_RATE` | 0.6364 | [0.4, inf) | -0.5967 | -8.38 |
| `DOWN_PAYMENT_RATIO` | -0.4224 | [-inf, -0.2772) | -0.5186 | -7.98 |
| `INST_RECENT_12M_LATE_COUNT` | 3 | [2, inf) | -0.5214 | -7.27 |
| `EXT_SOURCE_3` | 0.1285 | [-inf, 0.2289) | -1.0443 | -6.45 |
| `OCCUPATION_TYPE` | Drivers | Drivers | -0.3638 | -5.11 |
| `BUREAU_DEBT_CREDIT_RATIO` | 0.8161 | [0.7329, inf) | -0.5651 | -4.47 |
| `EMPLOYED_YEARS` | 2.261 | [1.692, 2.522) | -0.3568 | -4.27 |
| `BUREAU_DAYS_CREDIT_MIN` | -433 | [-501, inf) | -0.4858 | -1.12 |
| `BUREAU_ACTIVE_RATIO` | 1 | [0.6667, inf) | -0.3345 | -0.98 |
| `BUREAU_RECENT_12M_COUNT` | 2 | [2, 3) | -0.1234 | -0.47 |
| `EXT_SOURCE_1` | nan | MISSING | -0.0536 | -0.24 |
| `AGE_YEARS` | 39.33 | [35.98, 39.46) | -0.1136 | +0.44 |

This is the property that keeps scorecards alive in regulated lending: the explanation is not a post-hoc approximation of the model, it *is* the model, and a reviewer can reproduce it from the published WoE table and coefficients with a calculator.

## 6. Artefacts

- `artifacts\models\scorecard.joblib` - SHA-256 `0bd5c16a50cf40cc824f4988a8c529eb93c1823167377100972e042291e893fc`
- `reports/scorecard/iv_table.csv` - information value for every candidate
- `reports/scorecard/woe_bins.csv` - every bin of every selected feature
- `reports/scorecard/coefficients.csv` - fitted coefficients and point weights
