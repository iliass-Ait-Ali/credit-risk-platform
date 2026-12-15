# Application-form model - evidence

Model `c8aaf25b1625`, generated 2026-10-07T20:07:27+00:00.

**SIMULATED.** Trained on the public Home Credit dataset (Cash loans) using only inputs the CrediFlow form collects. Not validated for any real lender, market or currency.

## Held-out test performance

- ROC-AUC **0.6047**, PR-AUC 0.1144, Brier 0.0761, KS 0.1575
- calibration bias -0.00067
- instalment-to-income ratio alone: ROC-AUC 0.5152
- logistic regression on the same inputs: ROC-AUC 0.5840
- V1 champion with all 234 features, for reference: 0.7807

## Policy bands on the test split

| band | action | share of applicants | observed default rate |
| --- | --- | ---: | ---: |
| LOW | ACCEPT | 48.8% | 5.99% |
| MEDIUM | ACCEPT | 42.8% | 10.10% |
| HIGH | MANUAL_REVIEW | 8.3% | 13.65% |

Monotonic-constraint violations on 2,000 test rows: CREDIT_INCOME_RATIO=0, ANNUITY_INCOME_RATIO=0, EMPLOYED_YEARS=0
