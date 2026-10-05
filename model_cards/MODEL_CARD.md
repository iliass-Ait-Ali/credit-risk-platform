# Model Card - Credit Risk Payment-Difficulty Model

_Generated from evidence files on 2026-10-04. Every number here is read from a committed artefact; none is typed by hand._

## Model details

| Field | Value |
| --- | --- |
| Model | `lightgbm` |
| Version | `97aa2ae684da` |
| Type | gradient-boosted trees inside a fitted preprocessing pipeline |
| Calibration | `identity` (selected out-of-fold on validation) |
| Features | 235 gold columns (229 used by the estimator) |
| Training data | Home Credit `application_train`, 307,511 applicants |
| Split | 70/15/15 stratified, seed 42 |
| Artefact | `artifacts\models\lightgbm_calibrated.joblib` |
| Policy | `policy-v1` |

## Intended use

**Intended:** demonstrating an end-to-end credit-risk ML platform - feature engineering, validation, calibration, decisioning, explanation, governance and serving - on a public dataset, for portfolio and educational purposes.

**Prohibited:**

- any real lending, pricing or collections decision;
- any decision affecting a real person, in any jurisdiction;
- use as evidence of regulatory compliance;
- transfer to another portfolio, product or geography.

## Target definition

`TARGET = 1` means the client had **late payment beyond X days on at least one of the first Y instalments** of the loan. This is an *early payment-difficulty flag*, **not** a Basel default, not a charge-off, not 90-days-past-due. The platform therefore says "probability of payment difficulty" everywhere and never "PD".

There is no LGD, no EAD and no exposure at risk in this dataset, so no expected-loss figure is possible and none is produced.

## Performance

| Metric | Validation | Test |
| --- | ---: | ---: |
| ROC-AUC | 0.782481 | 0.780722 |
| PR-AUC | 0.275151 | 0.268964 |
| Brier | 0.066239 | 0.066402 |
| KS | 0.4268 | 0.4294 |
| Top-decile lift | 3.67 | 3.64 |

Legacy V0 champion, same task: test ROC-AUC **0.771109**. The V2 model gains **+0.009613**, almost entirely from the relational history features V0 never opened.

## Calibration

- Method selected: **identity**, chosen on out-of-fold validation log-loss.
- Test calibration bias: **-0.000317** (mean predicted 0.080397 vs observed 0.080714).
- Test expected calibration error: **0.003964**.

The model is fitted without class weighting precisely so that its output is a probability rather than a rank. V0's class-weighted score carried a **+0.311** bias and was still called a probability.

## Decision threshold and policy

- Review threshold: **0.0970**, chosen by expected-cost minimisation on validation.
- Decline threshold: **0.1940**.
- Simulated cost assumption: a missed default costs **10x** a lost good customer.

The cost matrix is **invented and configurable**. The threshold is therefore a demonstration of method, not a business recommendation; the sensitivity of the answer to that assumption is published in `reports/decisioning/`.

## Explainability

- Global: SHAP over the champion; ranking in `reports/explainability/`.
- Local: deterministic reason codes, 31.4% template coverage.
- No generated text anywhere in the explanation path; identical inputs always produce identical reason phrases.
- Protected attributes are suppressed from reason *phrases* even where the model uses them - which reduces the harm of a stated rationale without pretending the feature is absent from the model.

**Ceiling:** the strongest drivers are the `EXT_SOURCE_*` external scores, whose construction is undocumented. The platform can show that they dominate; it cannot say what they measure.

## Fairness

Subgroup metrics are published for 6 attributes. **5** trip the four-fifths screen (age_band, region_rating, education, family_status, gender).

This project **does not claim the model is fair** and never will. Fairness criteria are mutually incompatible when base rates differ; protected attributes are incomplete in this dataset; and disparate-impact analysis requires business-necessity context the data lacks. See `reports/fairness/`.

## Limitations

- No out-of-time validation is possible: the dataset carries only relative day offsets, so applications cannot be ordered on a calendar.
- Trained on accepted applicants only; no reject inference is possible, so the model is fitted on a survivorship-biased population.
- One lender, one geography, one period.
- Monitoring is simulated; this platform has no production traffic.
- The artefact is a joblib pickle: loading it executes code, so only artefacts produced by this repository should ever be loaded.

Full ledger: `KNOWN_LIMITATIONS.md`.

## Reproducibility

```bash
make pipeline    # bronze -> silver -> gold -> validate -> split -> train
                 # -> scorecard -> calibrate -> threshold -> explain
make governance  # this card, the data card and the validation report
```

Seed 42 throughout. Every stage writes a JSON manifest with SHA-256 digests of its inputs and outputs.

## Status

**Governance-aware educational prototype.** Approved for demonstration only. Not approved for, and never to be used for, real credit decisions.
