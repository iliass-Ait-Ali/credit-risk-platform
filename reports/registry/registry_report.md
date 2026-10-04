# Model Registry

Generated: `2026-08-19T19:30:51+00:00` | status: **PASS**

Regenerate with `python scripts/register.py` (or `make register`).

## 1. Two registries, two questions

| | Question it answers | Where |
| --- | --- | --- |
| MLflow | *What did we try?* Every run, including the losers. | `mlruns/` |
| Operational DB | *What is serving right now?* | `model_versions` table |

The serving path reads the second. V0's scorer loaded `best_model.joblib` by filename, which answers neither question and silently changes meaning whenever someone retrains.

MLflow experiment `credit-risk-platform`: **8** runs tracked (8 in this sync).

## 2. Registered versions

| Model | Version | Stage | Test ROC-AUC |
| --- | --- | :---: | ---: |
| `catboost` | `545fa4494145` | **candidate** | 0.779308 |
| `lightgbm` | `43df9e05e0ab` | **champion** | 0.785439 |
| `xgboost` | `86bc5a1f6eb6` | **challenger** | 0.785701 |
| `random_forest` | `06c83de14847` | **candidate** | 0.760847 |
| `decision_tree` | `eb65e087c28c` | **candidate** | 0.728910 |
| `logistic_regression` | `6c3e831a0a49` | **candidate** | 0.770227 |
| `dummy_prior` | `111dc9cd17b5` | **candidate** | 0.500000 |

Stages are `candidate → challenger → champion → retired`. Promotion to champion retires the incumbent in the same transaction: **exactly one champion at a time** is an invariant, not a convention, because two champions means the serving path is ambiguous.

## 3. Active serving configuration

| Field | Value |
| --- | --- |
| Champion | `lightgbm` |
| Version | `43df9e05e0ab` |
| Artefact | `artifacts/models/lightgbm.joblib` |
| Calibration | `identity` |
| Test ROC-AUC | 0.785439 |
| Policy | `policy-v1` |
| Review / decline | 0.0830 / 0.1660 |

A prediction is traceable to this exact pair: the audit trail stores both foreign keys, so a decision can be re-derived years later from the model and policy that produced it - not from whatever is on disk at the time of asking.

## 4. Lineage

```
raw data (SHA-256 per table)
  -> feature store (manifest per zone)
    -> split assignment (SHA-256)
      -> training run (MLflow run_id)
        -> model version (SHA-256, registry row)
          -> calibration method
            -> policy version
              -> prediction event (both FKs + payload digest)
```

Every arrow is a recorded identifier, so the chain is followable in either direction.
