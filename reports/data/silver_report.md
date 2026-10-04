# Silver Zone - Applicant History Aggregates

Generated: `2026-08-19T03:53:26+00:00` | runtime: 0.2s | DuckDB 1.5.5 | peak RSS 109 MB
Global status: **PASS**

Regenerate with `python scripts/build_silver.py` (or `make silver`).

## 1. What changed relative to V0

V0 read exactly one table (`application_train`) and ignored 2.4 GB of relational history. This layer reduces all six history tables to applicant-level features keyed by `SK_ID_CURR`: **87 features** across **6 blocks**, declared and computed from a single source of truth so the data and its documentation cannot diverge.

## 2. Blocks

| Block | Source tables | Rows | In modelling population | Coverage | Features | Parquet | Build |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bureau` | bureau | 305,811 | 263,491 | 85.7% | 22 | 9.7 MB | 0.0s |
| `bureau_balance` | bureau_balance, bureau | 134,542 | 92,231 | 30.0% | 8 | 1.8 MB | 0.0s |
| `previous_application` | previous_application | 338,857 | 291,057 | 94.6% | 18 | 12.1 MB | 0.0s |
| `installments_payments` | installments_payments | 339,587 | 291,643 | 94.8% | 14 | 7.9 MB | 0.0s |
| `credit_card_balance` | credit_card_balance | 103,558 | 86,905 | 28.3% | 15 | 4.1 MB | 0.0s |
| `POS_CASH_balance` | POS_CASH_balance | 337,252 | 289,444 | 94.1% | 10 | 2.4 MB | 0.0s |

Aggregates are computed for every applicant found in the history tables - including the unlabelled `application_test` population, since the same features must be computable at scoring time - so *Rows* exceeds the modelling population. *Coverage* is the share of the **307,511** `application_train` applicants that have any row in the block. It is deliberately below 100%: an applicant with no bureau file or no prior contract simply has no row here. The gold join must represent that absence explicitly - imputing zero would assert 'never delinquent' about someone with no history at all.

## 3. Feature availability matrix (leakage control)

Every declared feature carries an availability decision. **88 declared → 87 kept, 1 dropped.** Full matrix: `reports/feature_availability_matrix.csv`.

| Risk | Features |
| --- | ---: |
| NONE - inputs strictly predate the application | 80 |
| LOW - reviewed, documented, kept | 7 |
| LEAKAGE - inputs can post-date the application | 1 |

### Dropped features

Declared here rather than silently omitted, so the decision is auditable:

| Feature | Source | Why it was dropped |
| --- | --- | --- |
| `BUREAU_DAYS_CREDIT_UPDATE_MAX` | bureau | measured: DAYS_CREDIT_UPDATE reaches +372, i.e. 17 bureau rows (17 applicants) were refreshed AFTER the application date. The value would not have existed at scoring time, so the feature is declared and dropped rather than silently used |

### Kept but flagged LOW

| Feature | Why it is not a leak |
| --- | --- |
| `BUREAU_DURATION_MEAN` | DAYS_CREDIT_ENDDATE can point past the application (max +31,199) because it is the agreed end of the contract, which is known when the contract is signed - a scheduled date, not an observed outcome |
| `BB_MONTHS_COUNT` | MONTHS_BALANCE spans -96..0; month 0 is the application month (610,965 of 27.3M rows) and is the bureau's own reporting month, known when the bureau file is pulled |
| `BB_DPD_MONTHS` | shares the MONTHS_BALANCE=0 caveat: month 0 is the bureau's own reporting month for the application (610,965 of 27.3M rows), known when the file is pulled, so it is kept rather than trimmed - delinquency history reported before the application |
| `BB_DPD_RATIO` | shares the MONTHS_BALANCE=0 caveat: month 0 is the bureau's own reporting month for the application (610,965 of 27.3M rows), known when the file is pulled, so it is kept rather than trimmed - normalises delinquency by how much history the applicant has |
| `BB_WORST_STATUS` | shares the MONTHS_BALANCE=0 caveat: month 0 is the bureau's own reporting month for the application (610,965 of 27.3M rows), known when the file is pulled, so it is kept rather than trimmed - 'C' (closed) and 'X' (unknown) map to 0, not to a DPD level |
| `BB_STATUS_5_MONTHS` | shares the MONTHS_BALANCE=0 caveat: month 0 is the bureau's own reporting month for the application (610,965 of 27.3M rows), known when the file is pulled, so it is kept rather than trimmed - strongest delinquency signal available in the bureau file |
| `BB_RECENT_12M_DPD_MONTHS` | shares the MONTHS_BALANCE=0 caveat: month 0 is the bureau's own reporting month for the application (610,965 of 27.3M rows), known when the file is pulled, so it is kept rather than trimmed - recent delinquency weighs more than old delinquency |

## 4. Null profile

A null here means the aggregate is undefined for that applicant (e.g. a ratio whose denominator was zero, or a windowed statistic with no rows in the window) - not that the value is zero. Features with a high null share are reported so the pipeline's imputation choice is made with evidence rather than by default.

| Block | Feature | Null share |
| --- | --- | ---: |
| `bureau` | `BUREAU_ANNUITY_SUM` | 61.3% |
| `credit_card_balance` | `CC_MIN_PAYMENT_RATIO_MEAN` | 32.5% |
| `bureau` | `BUREAU_AMT_OVERDUE_MAX` | 30.4% |
| `credit_card_balance` | `CC_DRAWINGS_ATM_SUM` | 30.3% |
| `credit_card_balance` | `CC_RECENT_12M_UTILISATION_MEAN` | 18.0% |
| `previous_application` | `PREV_RATE_DOWN_PAYMENT_MEAN` | 5.9% |
| `bureau` | `BUREAU_DEBT_CREDIT_RATIO` | 3.1% |
| `bureau` | `BUREAU_AMT_DEBT_TOTAL` | 2.7% |
| `credit_card_balance` | `CC_UTILISATION_MEAN` | 1.1% |
| `credit_card_balance` | `CC_UTILISATION_MAX` | 1.1% |

## 5. Generated SQL

The aggregation SQL is rendered from the feature declarations, not hand-written, so it cannot drift from the matrix above. One block shown in full as an example; the rest are in `reports/data/silver_manifest.json`.

```sql
SELECT SK_ID_CURR,
       count(*) AS BB_MONTHS_COUNT,
       count(*) FILTER (WHERE bb.STATUS IN ('1', '2', '3', '4', '5')) AS BB_DPD_MONTHS,
       count(*) FILTER (WHERE bb.STATUS IN ('1', '2', '3', '4', '5')) * 1.0 / count(*) AS BB_DPD_RATIO,
       max(CASE WHEN bb.STATUS IN ('1', '2', '3', '4', '5') THEN CAST(bb.STATUS AS INTEGER) ELSE 0 END) AS BB_WORST_STATUS,
       count(*) FILTER (WHERE bb.STATUS = '5') AS BB_STATUS_5_MONTHS,
       count(*) FILTER (WHERE bb.STATUS = 'C') * 1.0 / count(*) AS BB_CLOSED_RATIO,
       count(*) FILTER (WHERE bb.STATUS = 'X') * 1.0 / count(*) AS BB_UNKNOWN_RATIO,
       count(*) FILTER (WHERE bb.STATUS IN ('1', '2', '3', '4', '5') AND bb.MONTHS_BALANCE >= -12) AS BB_RECENT_12M_DPD_MONTHS
FROM read_parquet('C:/Users/LEGIONE 5I PRO/Desktop/CreditRisk_ML_Project_Full/data/bronze/bureau_balance.parquet') AS bb JOIN read_parquet('C:/Users/LEGIONE 5I PRO/Desktop/CreditRisk_ML_Project_Full/data/bronze/bureau.parquet') AS b USING (SK_ID_BUREAU)
GROUP BY SK_ID_CURR
```

## 6. Provenance

| Block | Parquet SHA-256 |
| --- | --- |
| `bureau` | `4babfbf540faa01196ef77edbb21314c545109de39dcebd9f6e366bd96b2a557` |
| `bureau_balance` | `76ba8c43ac08ee0914b6eb254729abdbc52721e995d5ba3a5b1f957b1ac09d84` |
| `previous_application` | `e4d32320a908b1f19b1c26379775401c1d3e1ac047342518398be446378f8235` |
| `installments_payments` | `882e3f25f4d267157c3d996bc76c6e7d130dc1c5ffa5b862a7236c6e80cd6ea6` |
| `credit_card_balance` | `f4582131d27020ac801855f5056814b9e491d0d65e9afe8cd8353e0d834d21ac` |
| `POS_CASH_balance` | `5b1005c813ca2ab87e98ba6412e561a46e1122c3e35242a96f34b4afe6efd138` |

_Machine-readable version: `reports/data/silver_manifest.json`._
