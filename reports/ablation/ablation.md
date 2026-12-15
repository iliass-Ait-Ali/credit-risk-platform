# Feature-group ablation

Same split, preprocessing, LightGBM parameters and seed in every row.
The test partition is a previously exposed reporting holdout, not a pristine lockbox.

## 1. Single split

Δ is the arm's validation AUC minus the full model's, on the same rows, with a 1,000-resample paired bootstrap 95% interval.

| Feature set | Features | Validation ROC-AUC | Δ vs full [95% CI] | Reporting holdout ROC-AUC | Validation Brier | Calibration bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| application_only | 117 | 0.756411 | -0.0261 [-0.0306, -0.0218] | 0.755532 | 0.067913 | -0.00099 |
| application_plus_derived | 136 | 0.765753 | -0.0167 [-0.0205, -0.0130] | 0.764509 | 0.067456 | -0.00107 |
| full_relational | 229 | 0.782481 | - | 0.780722 | 0.066239 | -0.00134 |
| no_ext_source | 222 | 0.758276 | -0.0242 [-0.0290, -0.0197] | 0.751107 | 0.067936 | -0.00162 |
| ext_only | 7 | 0.721484 | -0.0610 [-0.0670, -0.0548] | 0.721456 | 0.069765 | -0.00039 |

Relational lift on validation: **+0.026070**.

Dependence on the EXT_SOURCE scores on validation: removing the 7 EXT_SOURCE inputs (`EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`, `EXT_SOURCE_COUNT`, `EXT_SOURCE_MAX`, `EXT_SOURCE_MEAN`, `EXT_SOURCE_MIN`) costs **0.0242** AUC.

## 2. Cross-validated re-estimate

stratified 5-fold on train+validation, seed 42 (261,385 rows). Δ is computed fold by fold against the full model fitted on the same fold.

| Feature set | Mean AUC ± SD | Mean Δ vs full ± SD | Δ range across folds |
| --- | ---: | ---: | ---: |
| application_only | 0.7536 ± 0.0037 | -0.0283 ± 0.0031 | [-0.0329, -0.0255] |
| application_plus_derived | 0.7626 ± 0.0029 | -0.0193 ± 0.0021 | [-0.0222, -0.0172] |
| full_relational | 0.7819 ± 0.0025 | - | - |
| no_ext_source | 0.7568 ± 0.0039 | -0.0251 ± 0.0026 | [-0.0278, -0.0215] |
| ext_only | 0.7203 ± 0.0031 | -0.0616 ± 0.0019 | [-0.0648, -0.0602] |

## 3. Subgroup behaviour without EXT_SOURCE

Validation split, both models cut at the served review threshold 0.0970. A four-fifths ratio below 0.8 trips the screen.

| Attribute | Four-fifths ratio: full | without EXT | AUC gap: full | without EXT |
| --- | ---: | ---: | ---: | ---: |
| age_band | 0.233 | 0.208 | 0.069 | 0.052 |
| region_rating | 0.335 | 0.296 | 0.005 | 0.015 |
| education | 0.422 | 0.387 | 0.031 | 0.022 |
| family_status | 0.511 | 0.502 | 0.054 | 0.054 |
| gender | 0.725 | 0.766 | 0.010 | 0.003 |
| income_band | 0.869 | 0.859 | 0.001 | 0.004 |

The EXT_SOURCE scores come from undocumented external sources. The no-EXT arm is reported as an alternative operating mode for transparency, not as a proposed champion.

This is evidence of predictive contribution in this dataset, not causal or financial impact.