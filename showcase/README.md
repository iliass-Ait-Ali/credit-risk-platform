# Credit Risk Decision Intelligence Platform

An end-to-end machine-learning platform for **early payment-difficulty risk**, rebuilt from an
offline notebook project into a validated, served and governed system. Built on the public
[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset.

> **Simulation only.** Not connected to any lender, never used on real applicants. The label is an
> early-instalment lateness flag, not a Basel default, so the model outputs a *probability of
> payment difficulty*. Every decision and every monetary figure shown is simulated.

The source code is in a private repository; this page presents the project, its evidence and its
honest limitations. The full executive report is included:
[Credit-Risk-Platform-Executive-Report.pdf](Credit-Risk-Platform-Executive-Report.pdf) (14 pages).

## Results at a glance

| | Legacy notebooks (V0) | This platform |
| --- | ---: | ---: |
| Source tables used | 1 of 8 | **8 of 8** (58.5 M rows) |
| Test ROC-AUC | 0.7711 | **0.7807** |
| Calibration bias (mean score − event rate) | +0.311 (score called a "probability") | **−0.0003** |
| Decision threshold | 0.50 (library default) | **0.097** (simulated expected-cost minimum of a binary reject rule, −36% simulated cost for that rule; 95% bootstrap interval 0.076–0.102) |
| Reusable scoring path | none | persisted pipeline that scores a raw applicant |
| Automated tests | 0 | **466**, 81.6% coverage on the CI lane |
| Leakage analysis | none | 108 features assessed, 1 rejected on measured evidence |

The gain comes almost entirely from using the relational history the original project never
opened (+0.026 validation AUC over the application table alone), not from a better algorithm.

**Dependencies, measured.** Removing the three opaque external scores (`EXT_SOURCE_1/2/3` and
the four inputs derived from them) costs **−0.024 validation AUC** (paired 95% CI −0.029 to
−0.020; 5-fold CV −0.025 ± 0.003) — as much as the whole relational-history lift. Those 7 of 229
inputs carry 21% of the model's total SHAP importance. The three-action policy actually served
(accept / review / decline) is costed separately from the binary rule behind the −36%: under
simulated review assumptions it costs 0.520 per applicant against 0.495 for the binary rule and
0.476 for the best threshold pair within review capacity.

## What was built

- **Data engineering:** DuckDB + Parquet bronze/silver/gold layers over 8 tables, 246 executable
  data-contract checks, a declarative leakage matrix, one canonical stratified split.
- **Modelling:** champion/challenger comparison with paired-bootstrap selection, a traditional
  WoE/IV scorecard, out-of-fold calibration selection, Optuna tuning reported as the null result it was.
- **Decisioning:** cost-based threshold with a published sensitivity analysis and a versioned policy
  that is separate from the model.
- **Responsible AI:** deterministic reason codes, SHAP, counterfactuals limited to actionable
  features, subgroup analysis that measures but never certifies, sex/age/family status excluded
  from the model.
- **Serving & governance:** FastAPI (15 routes), Streamlit dashboard (5 narrative sections),
  Postgres audit trail linking every prediction to its model and policy version, mandatory-reason
  human review, MLflow + operational registry, model/data cards, independent validation layer.
- **Engineering:** CI (lint, types, tests, Docker smoke), reproducible container images pinned to a
  lockfile, TLS reverse-proxy production stack.

## Screenshots

| Executive overview | Applicant decision |
| --- | --- |
| ![Executive overview](screenshots/01_overview.png) | ![Applicant decision](screenshots/02_applicant_decision.png) |
| ![Model evidence](screenshots/03_model_evidence.png) | ![Responsible AI](screenshots/04_responsible_ai.png) |

![Operations and monitoring](screenshots/05_operations.png)

## Honest limitations

This project is deliberately blunt about what it is not:

- **Approved for demonstration only**, not for real credit decisions. Three validation dimensions
  stay at REVIEW by design (discrimination gap, explainability ceiling from opaque external scores,
  subgroup disparities: 5 of 6 attributes trip the four-fifths screen).
- **No out-of-time validation:** the dataset has only relative day offsets. This is reported as
  *not available*, not simulated.
- **Monitoring is simulated:** there is no production traffic.
- The optional language-model assistant path has never been executed (no API key by choice).
- Optuna tuning covers LightGBM only; there is a single baseline database migration.

## Live demo

Not published yet.

## Contact

Add your preferred contact link here before publishing.
