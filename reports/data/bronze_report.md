# Bronze Zone - Build & Verification Record

Generated: `2026-08-19T03:18:33+00:00` | runtime: 129.1s | DuckDB 1.5.5 | memory limit `4GB`
Global status: **PASS**

Regenerate with `python scripts/build_bronze.py` (or `make bronze`).

## 1. What bronze is

A faithful, typed, column-compressed copy of the raw Kaggle tables. No business logic, no imputation, no feature semantics - those start at silver. Raw CSV stays immutable; bronze is derived and can be deleted and rebuilt at any time.

## 2. Tables

| Table | Rows | Cols | CSV | Parquet | Ratio | Convert |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `application_train` | 307,511 | 122 | 158 MB | 19 MB | ×8.3 | 8.1s |
| `application_test` | 48,744 | 121 | 25 MB | 3 MB | ×7.7 | 1.6s |
| `bureau` | 1,716,428 | 17 | 162 MB | 25 MB | ×6.5 | 6.7s |
| `bureau_balance` | 27,299,925 | 3 | 358 MB | 11 MB | ×31.7 | 18.7s |
| `previous_application` | 1,670,214 | 37 | 386 MB | 53 MB | ×7.3 | 11.7s |
| `POS_CASH_balance` | 10,001,358 | 8 | 375 MB | 84 MB | ×4.5 | 16.0s |
| `credit_card_balance` | 3,840,312 | 23 | 405 MB | 97 MB | ×4.2 | 22.1s |
| `installments_payments` | 13,605,401 | 8 | 690 MB | 238 MB | ×2.9 | 33.3s |
| **total** | **58,489,893** | | **2.50 GB** | **0.52 GB** | **×4.8** | |

Peak resident memory during the conversion: **623 MB** against 2.5 GB of input - the conversion is streaming, not in-memory.

## 3. Grain verification

Declared keys are claims until checked. Each row below is the check, not the claim.

| Table | Declared grain | Check | Result |
| --- | --- | --- | --- |
| `application_train` | one row per loan application (the modelling population) | `SK_ID_CURR` unique | **PASS** (307,511 rows, 307,511 distinct) |
| `application_train` | | `SK_ID_CURR` not null | **PASS** (0 nulls) |
| `application_test` | one row per scoring application (Kaggle submission set, unlabelled) | `SK_ID_CURR` unique | **PASS** (48,744 rows, 48,744 distinct) |
| `application_test` | | `SK_ID_CURR` not null | **PASS** (0 nulls) |
| `bureau` | one row per credit reported to the credit bureau | `SK_ID_BUREAU` unique | **PASS** (1,716,428 rows, 1,716,428 distinct) |
| `bureau` | | `SK_ID_BUREAU` not null | **PASS** (0 nulls) |
| `bureau_balance` | one row per bureau credit per month | `SK_ID_BUREAU + MONTHS_BALANCE` unique | **PASS** (27,299,925 rows, 27,299,925 distinct) |
| `bureau_balance` | | `SK_ID_BUREAU + MONTHS_BALANCE` not null | **PASS** (0 nulls) |
| `previous_application` | one row per previous Home Credit application | `SK_ID_PREV` unique | **PASS** (1,670,214 rows, 1,670,214 distinct) |
| `previous_application` | | `SK_ID_PREV` not null | **PASS** (0 nulls) |
| `POS_CASH_balance` | one row per previous POS/cash loan per month | `SK_ID_PREV + MONTHS_BALANCE` unique | **PASS** (10,001,358 rows, 10,001,358 distinct) |
| `POS_CASH_balance` | | `SK_ID_PREV + MONTHS_BALANCE` not null | **PASS** (0 nulls) |
| `credit_card_balance` | one row per previous credit card per month | `SK_ID_PREV + MONTHS_BALANCE` unique | **PASS** (3,840,312 rows, 3,840,312 distinct) |
| `credit_card_balance` | | `SK_ID_PREV + MONTHS_BALANCE` not null | **PASS** (0 nulls) |
| `installments_payments` | one row per instalment payment event | primary key | NOT DECLARED - no natural primary key: an instalment can be re-versioned (NUM_INSTALMENT_VERSION) and paid in several transactions |

## 4. Referential integrity

Orphans are expected: `application_train` holds 307,511 of the ~356,255 applicants in the full Home Credit population, so history rows belonging to `application_test` applicants have no parent in train. What matters is that the share is plausible and stable, not that it is 100%.

Row match and key match are reported separately because they can diverge: `credit_card_balance` links 89.1% of its contracts to `previous_application` but only 71.8% of its rows, i.e. the unlinked contracts carry more monthly history than average. Those rows still carry `SK_ID_CURR`, so they remain usable for applicant-level aggregates - only contract-level joins would lose them.

| Child | Key | Parent | Child rows | Orphans | Row match | Keys | Key match |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `bureau` | `SK_ID_CURR` | `application_train` | 1,716,428 | 251,103 | 0.8537 | 305,811 | 0.8616 |
| `bureau_balance` | `SK_ID_BUREAU` | `bureau` | 27,299,925 | 3,120,184 | 0.8857 | 817,395 | 0.9473 |
| `previous_application` | `SK_ID_CURR` | `application_train` | 1,670,214 | 256,513 | 0.8464 | 338,857 | 0.8589 |
| `POS_CASH_balance` | `SK_ID_PREV` | `previous_application` | 10,001,358 | 340,561 | 0.9659 | 936,325 | 0.9600 |
| `POS_CASH_balance` | `SK_ID_CURR` | `application_train` | 10,001,358 | 1,457,983 | 0.8542 | 337,252 | 0.8582 |
| `credit_card_balance` | `SK_ID_PREV` | `previous_application` | 3,840,312 | 1,082,816 | 0.7180 | 104,307 | 0.8910 |
| `credit_card_balance` | `SK_ID_CURR` | `application_train` | 3,840,312 | 612,347 | 0.8405 | 103,558 | 0.8392 |
| `installments_payments` | `SK_ID_PREV` | `previous_application` | 13,605,401 | 1,250,826 | 0.9081 | 997,752 | 0.9611 |
| `installments_payments` | `SK_ID_CURR` | `application_train` | 13,605,401 | 2,013,809 | 0.8520 | 339,587 | 0.8588 |

## 5. Sentinel values

Placeholders that must never be averaged, scaled or imputed as if they were measurements. V0 replaced `DAYS_EMPLOYED = 365243` with a median computed on the full table; the V2 pipeline will treat it as an explicit missing-plus-indicator.

| Table | Column | Sentinel | Rows | Share |
| --- | --- | ---: | ---: | ---: |
| `application_train` | `DAYS_EMPLOYED` | 365,243 | 55,374 | 0.1801 |
| `application_test` | `DAYS_EMPLOYED` | 365,243 | 9,274 | 0.1903 |
| `previous_application` | `DAYS_FIRST_DRAWING` | 365,243 | 934,444 | 0.5595 |
| `previous_application` | `DAYS_FIRST_DUE` | 365,243 | 40,645 | 0.0243 |
| `previous_application` | `DAYS_LAST_DUE_1ST_VERSION` | 365,243 | 93,864 | 0.0562 |
| `previous_application` | `DAYS_LAST_DUE` | 365,243 | 211,221 | 0.1265 |
| `previous_application` | `DAYS_TERMINATION` | 365,243 | 225,913 | 0.1353 |

## 6. Engine benchmark (ADR-011)

Same applicant-level aggregation over `bureau` (162 MB CSV), one process, cold-ish cache.

| Engine | Time | RSS delta | Reads | Groups |
| --- | ---: | ---: | --- | ---: |
| DuckDB (parquet) | 0.07s | 10 MB | parquet, projection pushdown (4 of 17 columns) | 305,811 |
| pandas (CSV) | 3.85s | 234 MB | full CSV into memory (all 17 columns) | 305,811 |

DuckDB is **58.3×** faster here and both engines produce the same 305,811 applicant groups (agreement: True). The pandas DataFrame alone occupies 473 MB for the smallest history table; `installments_payments` is 4× larger, which is what makes the pandas route impractical for the full silver build.

## 7. Provenance

| Table | Parquet SHA-256 |
| --- | --- |
| `application_train` | `b99696f0f34115c62a97e68fc4dda576f6d2bca69c272f6eb152631becfcce9d` |
| `application_test` | `e24f512d231ed2513c6c0c1bdb820b6bcc96da42894064c94c6978283eec16a7` |
| `bureau` | `53c8cc2f5e29e0b5d659bd791fb7a8d96228d6a0cc5093a99bd5404c718756c5` |
| `bureau_balance` | `5003856a1de649f44896fa884b730b94b286889d7cd9512467dbe6d8196c19b5` |
| `previous_application` | `c8e0ce1fb14b3cc258e0d17fb86c46798e239c9acbea8f2a4a5fb2efe19bee62` |
| `POS_CASH_balance` | `70d259359c47663877b0645c3ee33d7170ba6151d89d887c1dfaa0fe5ae17a67` |
| `credit_card_balance` | `e7e7ee831b3a25e539d21462ffcdeafd95769dae5d28aabc9c3fec6dd7025c89` |
| `installments_payments` | `3ec4f020e1dac099c437b0efbccd106c38295999805c3d28d0229aecd57a61d3` |

_Machine-readable version: `reports/data/bronze_manifest.json` (includes per-column dtypes and null counts)._
