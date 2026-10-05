# Model Registry

Generated: `2026-10-05T07:35:48+00:00` | status: **PASS**

Regenerate with `python scripts/register.py` (or `make register`).

## 1. Two registries, two questions

| | Question it answers | Where |
| --- | --- | --- |
| MLflow | *What did we try?* Every run, including the losers. | `mlruns/` |
| Operational DB | *What is serving right now?* | `model_versions` table |

The serving path reads the second. V0's scorer loaded `best_model.joblib` by filename, which answers neither question and silently changes meaning whenever someone retrains.

MLflow experiment `credit-risk-platform`: **10** runs tracked (2 in this sync).

## 2. Registered versions

| Model | Version | Stage | Test ROC-AUC |
| --- | --- | :---: | ---: |
| `lightgbm` | `34cc075c2c01` | **champion** | 0.780722 |

Stages are `candidate → challenger → champion → retired`. Promotion to champion retires the incumbent in the same transaction: **exactly one champion at a time** is an invariant, not a convention, because two champions means the serving path is ambiguous.

## 3. Active serving configuration

| Field | Value |
| --- | --- |
| Champion | `lightgbm` |
| Version | `34cc075c2c01` |
| Artefact | `artifacts/models/lightgbm.joblib` |
| Calibration | `identity` |
| Test ROC-AUC | 0.780722 |
| Policy | `policy-v1` |
| Review / decline | 0.0970 / 0.1940 |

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
