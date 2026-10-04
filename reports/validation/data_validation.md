# Data Validation - Contract Results

Generated: `2026-08-19T17:57:31+00:00` | runtime: 1.5s
Global status: **PASS** (246 pass, 0 fail, 0 skip)

Regenerate with `python scripts/validate_data.py` (or `make validate`). The script exits non-zero on any failure, so it works as a CI gate.

## 1. Why contracts rather than diagnostics

V0 printed missing-value tables and range summaries into notebook output and moved on; nothing could fail. Here every statement about the data is an executable predicate with a PASS/FAIL and the count of offending rows. The same contract objects drive this report and `tests/unit/test_contracts.py`.

## 2. Results by table

| Table | Checks | Pass | Fail | Skip | Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| `application_features` | 124 | 124 | 0 | 0 | **PASS** |
| `application_scoring` | 122 | 122 | 0 | 0 | **PASS** |

## 3. Failures

None. Every declared invariant holds on the current gold tables.

## 4. What is actually checked

| Check | Meaning |
| --- | --- |
| `row_count` / `column_count` | the table has the expected shape |
| `primary_key_unique` | one row per applicant, no silent join fan-out |
| `forbidden_column_absent` | the label and every availability-dropped feature stay out of the feature matrix |
| `finite` | no ratio produced ±inf, i.e. every denominator is guarded |
| `not_null` / `max_null_share` | required fields are populated within a stated budget |
| `minimum` / `maximum` | values stay inside their physically possible range |
| `allowed_values` | categorical columns contain no unseen category |
| `unique` | identifier columns are identifiers |

## 5. Notable invariants

- `DAYS_BIRTH`, `DAYS_REGISTRATION`, `DAYS_ID_PUBLISH` must never be positive: a positive relative offset would mean the field was recorded after the application.
- `PREV_DAYS_DECISION_MAX <= -1`: every previous decision strictly predates the current application.
- `AGE_YEARS` between 18 and 100, `EMPLOYED_YEARS` at most 100 - the check that would have caught V0 treating the `DAYS_EMPLOYED` sentinel as a 1,000-year employment.
- `EXT_SOURCE_*` bounded to [0, 1]; `EXT_SOURCE_COUNT` to [0, 3].
- All six `HAS_*_HISTORY` indicators are strictly binary and never null.

_Machine-readable version: `reports/validation/data_validation.json`._
