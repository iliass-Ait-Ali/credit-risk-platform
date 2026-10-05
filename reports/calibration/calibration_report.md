# Probability Calibration

Generated: `2026-10-04T02:46:44+00:00` | model: `lightgbm` | runtime: 10.0s
Selected method: **uncalibrated** | status: **PASS**

Regenerate with `python scripts/calibrate_model.py` (or `make calibrate`).

## 1. Why this phase is mandatory

A ranking model and a probability model are different claims. V0 made the second claim while only ever testing the first: its class-weighted score averaged **0.392** against an observed event rate of **0.081**, a bias of **+0.311**, and was still reported as a probability of default.

The V2 models are fitted without class weighting, so they start much closer to calibrated - but 'closer' is not a measurement, so all three methods are compared on evidence below.

## 2. Method comparison

Calibrators are fitted on **validation** only. The test rows are scored once, after selection, and played no part in choosing the method.

Two validation rows are shown per method, and the difference between them is the point of this section. **Out-of-fold** scores come from 5-fold cross-fitting inside validation, so no row is scored by a calibrator fitted on it. **In-sample** scores come from the calibrator fitted on all of validation and applied straight back to it. Isotonic regression reports a *perfect* in-sample ECE of 0.000000 - and is the worst of the three on test. Selecting on in-sample calibration metrics therefore picks the most overfitting method every time, which is why selection reads the out-of-fold row only.

| Split | Method | ROC-AUC | Log-loss | Brier | Mean pred. | Observed | Bias | ECE | MCE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| validation (out-of-fold) | **uncalibrated** | 0.782481 | 0.238580 | 0.066239 | 0.079395 | 0.080734 | -0.001339 | 0.004676 | 0.013300 |
| validation (out-of-fold) | Platt (sigmoid) | 0.782351 | 0.238627 | 0.066259 | 0.080735 | 0.080734 | +0.000001 | 0.004224 | 0.019817 |
| validation (out-of-fold) | isotonic | 0.780170 | 0.240397 | 0.066394 | 0.080689 | 0.080734 | -0.000045 | 0.004818 | 0.013469 |
| validation (in-sample) | **uncalibrated** | 0.782481 | 0.238580 | 0.066239 | 0.079395 | 0.080734 | -0.001339 | 0.004676 | 0.013300 |
| validation (in-sample) | Platt (sigmoid) | 0.782481 | 0.238564 | 0.066239 | 0.080736 | 0.080734 | +0.000002 | 0.004358 | 0.019312 |
| validation (in-sample) | isotonic | 0.784125 | 0.237625 | 0.066049 | 0.080734 | 0.080734 | -0.000000 | 0.000000 | 0.000000 |
| test | **uncalibrated** | 0.780722 | 0.239316 | 0.066402 | 0.080397 | 0.080714 | -0.000317 | 0.003964 | 0.013785 |
| test | Platt (sigmoid) | 0.780722 | 0.239332 | 0.066412 | 0.081756 | 0.080714 | +0.001043 | 0.004108 | 0.021269 |
| test | isotonic | 0.780191 | 0.242736 | 0.066460 | 0.081800 | 0.080714 | +0.001086 | 0.003357 | 0.014167 |

**ECE** is the bin-weighted mean gap between predicted and observed rates over score *quantiles*; **MCE** is the worst single bin. Quantile bins are used because with an 8% event rate equal-width bins would put almost everyone in the first bin and measure the score distribution rather than the calibration.

## 3. Selection

- Rule: lowest validation log-loss among methods costing less than 0.002 ROC-AUC versus the uncalibrated score; ties on Brier.
- Admissible: `identity`, `sigmoid`.
- Rejected for costing too much discrimination: `isotonic`.
- Fitted on: validation split. Test labels used in selection: **False**.

### Platt parameters

`logit(p) = 1.008185 * logit(raw) + 0.037177`

A slope near 1 and an intercept near 0 mean the raw score was already close to a probability; a slope below 1 means the raw score was over-confident.

## 4. What may now be said

After this step the output of `artifacts\models\lightgbm_calibrated.joblib` may be described as a **calibrated probability of payment difficulty**.

It may **not** be described as a probability of default in the Basel sense: the label is an early-instalment payment-difficulty flag, not a 90-days-past-due default (`KNOWN_LIMITATIONS.md` §1). The wording matters more than the number.

## 5. Consequence for the decision threshold

Calibration changes the *scale* of the score, so a threshold chosen on the raw score is meaningless afterwards. Almost no applicant exceeds 0.5 once the score is a genuine probability of an 8%-base-rate event - which is why the threshold is chosen by expected-cost minimisation in Phase 11 and never left at 0.5.

## 6. Artefact

- `artifacts\models\lightgbm_calibrated.joblib` (1.4 MB)
- SHA-256: `97aa2ae684dab1c7dc61f3268a984bd535b17aaf006398df354e7ea5e004711d`

The artefact wraps the fitted pipeline *and* the calibrator, so the calibrated inference path is a single object: raw applicant frame in, calibrated probability out.

![calibration curves](calibration_curves.png)

_Machine-readable version: `reports/calibration/calibration.json`; tabular: `calibration_comparison.csv`._
