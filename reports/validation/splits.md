# Canonical Split - Experimental Protocol

Generated: `2026-08-19T18:01:06+00:00` | status: **PASS**

Regenerate with `python scripts/build_splits.py` (or `make splits`).

## 1. Protocol

| Setting | Value |
| --- | --- |
| random seed | `42` |
| stratified on | `TARGET` |
| train / validation / test | 70% / 15% / 15% |
| out-of-time split | **NOT AVAILABLE - dataset carries no absolute dates (ADR-005)** |

The split is stored as an assignment table (`SK_ID_CURR` -> label), not as three copies of the feature matrix, so train and test are always views over one gold table and cannot drift apart in content.

## 2. Result

| Split | Rows | Share | Event rate |
| --- | ---: | ---: | ---: |
| train | 215,258 | 70.0% | 0.080731 |
| validation | 46,127 | 15.0% | 0.080734 |
| test | 46,126 | 15.0% | 0.080714 |
| **total** | **307,511** | 100.0% | |

Split artefact SHA-256: `32b6b9209253b6c21d5aaef20a557e195e06c5b3609cb37279b9f4ec16da2fb6`

## 3. Checks

| Check | Result | Detail |
| --- | :---: | --- |
| every_applicant_assigned_once | **PASS** | 307511 of 307511 |
| shares_match_the_protocol | **PASS** | {'train': 0.700001, 'validation': 0.150001, 'test': 0.149998} |
| stratification_preserves_the_event_rate | **PASS** | {'base_rate': 0.08072881945686496, 'train': 0.08073102974105492, 'validation': 0.08073362672621241, 'test': 0.08071369726401596} |

## 4. Rules that follow

- Preprocessing statistics are fitted on **train only**.
- Hyperparameter search and calibration use **train and validation only**.
- The **test** split is scored once, after model selection is frozen.
- No out-of-time evaluation is reported, because the public Home Credit release carries no absolute application date (ADR-005). Inventing one would be fabrication.
