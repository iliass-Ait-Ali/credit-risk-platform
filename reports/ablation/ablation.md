# Relational feature ablation

Same split, preprocessing, LightGBM parameters and seed in every row.
The test partition is a previously exposed reporting holdout, not a pristine lockbox.

| Feature set | Features | Validation ROC-AUC | Reporting holdout ROC-AUC |
| --- | ---: | ---: | ---: |
| application_only | 117 | 0.756411 | 0.755532 |
| application_plus_derived | 136 | 0.765753 | 0.764509 |
| full_relational | 229 | 0.782481 | 0.780722 |

Relational lift on validation: **+0.026070**.

This is evidence of predictive contribution in this dataset, not causal or financial impact.