# Independent Model Validation Report

_Generated on 2026-10-05T07:53:05+00:00 from committed evidence files._

## Method

This layer reads evidence files produced by the development phases and turns them into verdicts. It deliberately re-derives nothing: a validator that recomputes the developer's numbers with the developer's code is a second opinion from the same brain, not an independent one. What it checks independently is that each claim is supported by a committed artefact and sits inside a stated tolerance.

Conservatism is structural: a dimension with no evidence reads `NOT ASSESSED`, a capability the data cannot support reads `NOT AVAILABLE`, and the global verdict is the **worst** dimension - never an average.

## Verdict matrix

| Dimension | Verdict | Evidence | Detail |
| --- | :---: | --- | --- |
| Legacy baseline reproducibility | **PASS** | `reports/baseline/baseline_metrics.json` | V0 baseline reproduces exactly; test ROC-AUC 0.771109 |
| Data integrity | **PASS** | `reports/data/bronze_manifest.json` | 8 raw tables profiled, every declared key verified |
| Data contracts | **PASS** | `reports/validation/data_validation.json` | 246 contract checks pass, 0 fail |
| Leakage control | **PASS** | `reports/data/gold_manifest.json` | 108 features assessed for availability, 1 dropped on measured evidence |
| Experimental protocol | **PASS** | `reports/validation/splits.json` | stratified 70/15/15; event-rate spread 0.00002 |
| Discrimination | **REVIEW** | `reports/models/benchmark.json` | train-validation gap 0.0794 suggests overfitting |
| Calibration | **PASS** | `reports/calibration/calibration.json` | method 'identity' selected out-of-fold; test bias -0.000317, ECE 0.003964 |
| Threshold / policy | **PASS** | `reports/decisioning/threshold_lab.json` | threshold 0.0970 chosen by expected-cost minimisation (36.3% cheaper than 0.50) under a simulated cost matrix |
| Explainability | **REVIEW** | `reports/explainability/validation.json` | deterministic reason codes, 31.4% template coverage; the strongest drivers remain the undocumented EXT_SOURCE_* scores, which is an explainability ceiling this dataset cannot lift |
| Subgroup performance | **REVIEW** | `reports/fairness/validation.json` | 5 of 6 attributes trip the four-fifths screen (age_band, region_rating, education, family_status, gender); measurement published, no compliance conclusion drawn |
| Inference contract | **PASS** | `reports/validation/inference_contract.json` | raw gold row scores end to end through the persisted artefact; column order and identifier are inert |
| Hyperparameter optimisation | **PASS** | `reports/tuning/study.json` | study completed (25 trials); CV improvement +0.0094 did not transfer to validation (-0.001617), but the overfitting gap fell -0.0519. Champion unchanged - a tie on the selection metric is not a reason to swap what is serving |
| Model registry | **PASS** | `reports/registry/registry.json` | 1 versions registered, exactly one champion (lightgbm:34cc075c2c01); 10 runs tracked in MLflow |
| Audit trail | **PASS** | `reports/validation/audit_summary.json` | 3 prediction(s) persisted with model and policy foreign keys; 1 human review(s), 0 override(s) |
| Temporal / out-of-time validation | **NOT AVAILABLE** | n/a | the public Home Credit release carries only relative day offsets, so applications cannot be ordered on a calendar (ADR-005). A simulated date split would manufacture a claim the data cannot support |
| Monitoring | **SIMULATED** | `reports/monitoring/monitoring.json` | drift measured on deliberately perturbed data; this platform has no production traffic and never will in its current form |

| Verdict | Count |
| --- | ---: |
| REVIEW | 3 |
| SIMULATED | 1 |
| NOT AVAILABLE | 1 |
| PASS | 11 |

## Global status

```
APPROVED FOR DEMONSTRATION ONLY
NOT APPROVED FOR REAL CREDIT DECISIONS
```

Dimensions preventing anything stronger than demonstration status:

- Discrimination
- Explainability
- Subgroup performance

## What would change this verdict

| Dimension | Requirement |
| --- | --- |
| Subgroup performance | cannot exceed `REVIEW` in this project - see the fairness report for why a `PASS` would be an unfounded claim |
| Temporal validation | cannot be assessed without absolute dates; the dataset does not contain them |
| Monitoring | cannot exceed `SIMULATED` without production traffic |
| Explainability | would need drivers whose construction is documented; `EXT_SOURCE_*` are opaque by publication |

Three of the four are properties of the data and the deployment context, not of the engineering. Saying so is more useful than engineering around them until they appear to pass.
