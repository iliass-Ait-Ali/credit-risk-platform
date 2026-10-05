# Data Card - Home Credit Default Risk

_Generated from evidence files on 2026-10-05._

## Source

Public Kaggle release of the Home Credit Default Risk competition: eight relational tables covering applications, credit-bureau records, previous applications and their monthly balances.

## Scale

| | Value |
| --- | ---: |
| Raw tables | 8 |
| Raw rows | 58,489,893 |
| Raw size (CSV) | 2.50 GB |
| Bronze size (Parquet) | 0.52 GB |
| Modelling applicants | 307,511 |
| Event rate | 0.080729 |
| Gold columns | 235 |
| History features | 87 |

## Zones

| Zone | Contents |
| --- | --- |
| `raw` | immutable Kaggle CSVs; never modified |
| `bronze` | typed Parquet copy; storage change only, no cleaning |
| `silver` | applicant-level history aggregates, one file per source table |
| `gold` | model-ready applicant table with explicit `HAS_*_HISTORY` indicators |

## Known data properties

- `DAYS_EMPLOYED = 365243` is a not-employed sentinel on **18.01%** of applications; it is flagged and nulled, never averaged.
- `EXT_SOURCE_1` is missing on 56.4% of applications; missingness is modelled explicitly via `EXT_SOURCE_COUNT` rather than imputed away.
- History coverage is partial: bureau 85.7%, previous applications 94.6%, credit cards 28.3%. Absence is represented as NULL plus an indicator, never as zero.
- 2,345 credit-card months carry a **negative** balance (overpaid cards), so utilisation is legitimately negative for some applicants.
- No absolute dates exist anywhere in the release.

## Collection and consent

Published by Home Credit for a public competition. This project has no visibility into how the data was collected, what consent was obtained, or how the population was selected - which is itself a limitation on any fairness claim.

## Availability analysis

Every one of the 108 declared features carries an availability decision; 1 were dropped on measured evidence of post-application information. See `reports/feature_availability_matrix.csv`.
