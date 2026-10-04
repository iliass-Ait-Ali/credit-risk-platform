# Gold Zone - Model-Ready Applicant Table

Generated: `2026-08-19T04:10:00+00:00` | runtime: 7.5s | peak RSS 142 MB
Global status: **PASS**

Regenerate with `python scripts/build_gold.py` (or `make gold`).

## 1. Shape

| | Modelling (`application_train`) | Scoring (`application_test`) |
| --- | ---: | ---: |
| Rows | 307,511 | 48,744 |
| Columns | 235 | 234 |
| Event rate | 0.080729 | n/a (unlabelled) |
| Parquet | 62.9 MB | 10.9 MB |

Column budget for the modelling table:

| Group | Columns |
| --- | ---: |
| raw application columns (incl. `SK_ID_CURR`, `TARGET`) | 122 |
| application-level derived features | 20 |
| history aggregates from silver | 87 |
| `HAS_*_HISTORY` indicators | 6 |
| **total** | **235** |

The scoring table is built by the same code path from `application_test` and carries the identical schema minus `TARGET`. That is the check V0 could not perform at all: it had no reusable path from a raw applicant to a feature vector.

## 2. History coverage as modelled

Each `HAS_*_HISTORY` flag is 1 when the applicant actually appears in that silver block. Absence stays NULL in the value columns; the flag is what the model learns from (ADR-015).

| Indicator | Share of applicants |
| --- | ---: |
| `HAS_BUREAU_HISTORY` | 85.7% |
| `HAS_BUREAU_BALANCE_HISTORY` | 30.0% |
| `HAS_PREVIOUS_APPLICATION_HISTORY` | 94.6% |
| `HAS_INSTALLMENTS_PAYMENTS_HISTORY` | 94.8% |
| `HAS_CREDIT_CARD_BALANCE_HISTORY` | 28.3% |
| `HAS_POS_CASH_BALANCE_HISTORY` | 94.1% |

## 3. Availability matrix

Now covers application features as well as history aggregates: **108 declared → 107 kept, 1 dropped** (20 of them application-level). Full matrix: `reports/feature_availability_matrix.csv`.

## 4. Structural checks

| Check | Result |
| --- | --- |
| target_present_in_modelling_table | **PASS** |
| target_absent_from_scoring_table | **PASS** |
| one_row_per_applicant | **PASS** (307511) |
| schema_parity_between_modelling_and_scoring | **PASS** (235 vs 234 (+TARGET)) |
| every_history_block_has_an_indicator | **PASS** |
| no_dropped_feature_reached_gold | **PASS** |

## 5. Highest null shares

Nothing here is imputed: imputation is a fitted statistic and belongs in the pipeline (Phase 4), where it can be fitted on training data only. V0 imputed on the full table before splitting, which is the leakage this layering prevents.

| Column | Null share |
| --- | ---: |
| `CC_MIN_PAYMENT_RATIO_MEAN` | 80.7% |
| `CC_DRAWINGS_ATM_SUM` | 80.1% |
| `CC_RECENT_12M_UTILISATION_MEAN` | 76.8% |
| `BUREAU_ANNUITY_SUM` | 74.0% |
| `CC_UTILISATION_MEAN` | 72.0% |
| `CC_UTILISATION_MAX` | 72.0% |
| `CC_MONTHS_COUNT` | 71.7% |
| `CC_CARD_COUNT` | 71.7% |
| `CC_BALANCE_MEAN` | 71.7% |
| `CC_BALANCE_MAX` | 71.7% |
| `CC_LIMIT_MEAN` | 71.7% |
| `CC_DRAWINGS_TOTAL_SUM` | 71.7% |
| `CC_SK_DPD_MAX` | 71.7% |
| `CC_SK_DPD_DEF_MAX` | 71.7% |
| `CC_DPD_MONTHS` | 71.7% |

## 6. Generated SQL

```sql
SELECT base.*,
       CAST(s_bureau.SK_ID_CURR IS NOT NULL AS INTEGER) AS HAS_BUREAU_HISTORY,
       s_bureau.* EXCLUDE (SK_ID_CURR),
       CAST(s_bureau_balance.SK_ID_CURR IS NOT NULL AS INTEGER) AS HAS_BUREAU_BALANCE_HISTORY,
       s_bureau_balance.* EXCLUDE (SK_ID_CURR),
       CAST(s_previous_application.SK_ID_CURR IS NOT NULL AS INTEGER) AS HAS_PREVIOUS_APPLICATION_HISTORY,
       s_previous_application.* EXCLUDE (SK_ID_CURR),
       CAST(s_installments_payments.SK_ID_CURR IS NOT NULL AS INTEGER) AS HAS_INSTALLMENTS_PAYMENTS_HISTORY,
       s_installments_payments.* EXCLUDE (SK_ID_CURR),
       CAST(s_credit_card_balance.SK_ID_CURR IS NOT NULL AS INTEGER) AS HAS_CREDIT_CARD_BALANCE_HISTORY,
       s_credit_card_balance.* EXCLUDE (SK_ID_CURR),
       CAST(s_pos_cash_balance.SK_ID_CURR IS NOT NULL AS INTEGER) AS HAS_POS_CASH_BALANCE_HISTORY,
       s_pos_cash_balance.* EXCLUDE (SK_ID_CURR)
FROM (SELECT a.*,
       CAST(a.DAYS_EMPLOYED = 365243 AS INTEGER) AS FLAG_DAYS_EMPLOYED_ANOMALY,
       -nullif(a.DAYS_EMPLOYED, 365243) / 365.25 AS EMPLOYED_YEARS,
       -a.DAYS_BIRTH / 365.25 AS AGE_YEARS,
       nullif(a.DAYS_EMPLOYED, 365243) / nullif(a.DAYS_BIRTH, 0) AS EMPLOYED_LIFE_RATIO,
       a.AMT_CREDIT / nullif(a.AMT_INCOME_TOTAL, 0) AS CREDIT_INCOME_RATIO,
       a.AMT_ANNUITY / nullif(a.AMT_INCOME_TOTAL, 0) AS ANNUITY_INCOME_RATIO,
       a.AMT_ANNUITY / nullif(a.AMT_CREDIT, 0) AS CREDIT_TERM,
       a.AMT_CREDIT / nullif(a.AMT_GOODS_PRICE, 0) AS CREDIT_GOODS_RATIO,
       (a.AMT_GOODS_PRICE - a.AMT_CREDIT) / nullif(a.AMT_GOODS_PRICE, 0) AS DOWN_PAYMENT_RATIO,
       a.AMT_INCOME_TOTAL / nullif(a.CNT_FAM_MEMBERS, 0) AS INCOME_PER_PERSON,
       a.AMT_CREDIT / nullif(a.CNT_FAM_MEMBERS, 0) AS CREDIT_PER_PERSON,
       a.CNT_CHILDREN / nullif(a.CNT_FAM_MEMBERS, 0) AS CHILDREN_RATIO,
       list_avg(list_filter([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3], x -> x IS NOT NULL)) AS EXT_SOURCE_MEAN,
       list_min(list_filter([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3], x -> x IS NOT NULL)) AS EXT_SOURCE_MIN,
       list_max(list_filter([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3], x -> x IS NOT NULL)) AS EXT_SOURCE_MAX,
       len(list_filter([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3], x -> x IS NOT NULL)) AS EXT_SOURCE_COUNT,
       coalesce(a.FLAG_DOCUMENT_2, 0) + coalesce(a.FLAG_DOCUMENT_3, 0) + coalesce(a.FLAG_DOCUMENT_4, 0) + coalesce(a.FLAG_DOCUMENT_5, 0) + coalesce(a.FLAG_DOCUMENT_6, 0) + coalesce(a.FLAG_DOCUMENT_7, 0) + coalesce(a.FLAG_DOCUMENT_8, 0) + coalesce(a.FLAG_DOCUMENT_9, 0) + coalesce(a.FLAG_DOCUMENT_10, 0) + coalesce(a.FLAG_DOCUMENT_11, 0) + coalesce(a.FLAG_DOCUMENT_12, 0) + coalesce(a.FLAG_DOCUMENT_13, 0) + coalesce(a.FLAG_DOCUMENT_14, 0) + coalesce(a.FLAG_DOCUMENT_15, 0) + coalesce(a.FLAG_DOCUMENT_16, 0) + coalesce(a.FLAG_DOCUMENT_17, 0) + coalesce(a.FLAG_DOCUMENT_18, 0) + coalesce(a.FLAG_DOCUMENT_19, 0) + coalesce(a.FLAG_DOCUMENT_20, 0) + coalesce(a.FLAG_DOCUMENT_21, 0) AS DOCUMENT_COUNT,
       coalesce(a.FLAG_MOBIL, 0) + coalesce(a.FLAG_EMP_PHONE, 0) + coalesce(a.FLAG_WORK_PHONE, 0) + coalesce(a.FLAG_CONT_MOBILE, 0) + coalesce(a.FLAG_PHONE, 0) + coalesce(a.FLAG_EMAIL, 0) AS CONTACT_COUNT,
       coalesce(a.REG_REGION_NOT_LIVE_REGION, 0) + coalesce(a.REG_REGION_NOT_WORK_REGION, 0) + coalesce(a.LIVE_REGION_NOT_WORK_REGION, 0) + coalesce(a.REG_CITY_NOT_LIVE_CITY, 0) + coalesce(a.REG_CITY_NOT_WORK_CITY, 0) + coalesce(a.LIVE_CITY_NOT_WORK_CITY, 0) AS REGION_MISMATCH_COUNT,
       -a.DAYS_LAST_PHONE_CHANGE / 365.25 AS YEARS_LAST_PHONE_CHANGE
FROM read_parquet('C:/Users/LEGIONE 5I PRO/Desktop/CreditRisk_ML_Project_Full/data/bronze/application_train.parquet') AS a) AS base
LEFT JOIN read_parquet('C:/Users/LEGIONE 5I PRO/Desktop/CreditRisk_ML_Project_Full/data/silver/bureau.parquet') AS s_bureau ON base.SK_ID_CURR = s_bureau.SK_ID_CURR
LEFT JOIN read_parquet('C:/Users/LEGIONE 5I PRO/Desktop/CreditRisk_ML_Project_Full/data/silver/bureau_balance.parquet') AS s_bureau_balance ON base.SK_ID_CURR 
```

## 7. Provenance

- `data/gold/application_features.parquet` — `37cde4b8f92fe393f033f60d2bf62a38c9e292b775f95f4bfc1e115f74dc947b`
- `data/gold/application_scoring.parquet` — `ea274e936326ce0275f3adf3ec30c04b20d8820ea940f41b4417c78c80ca828b`

_Machine-readable version: `reports/data/gold_manifest.json`._
