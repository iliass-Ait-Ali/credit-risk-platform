# Career packaging (drafts - edit to your voice)

Every number below is traceable to a committed evidence file (see the executive report, Appendix A).

## CV bullets (pick 4-5)

- Rebuilt a notebook-only credit-risk study into an end-to-end ML platform on 58.5 M rows (8 relational tables): DuckDB/Parquet data layers, 246 executable data contracts, leakage matrix, calibrated LightGBM scoring (test ROC-AUC 0.771 -> 0.781; calibration bias +0.311 -> -0.0003).
- Replaced an arbitrary 0.50 decision threshold with a cost-based one (-36% simulated cost for the binary reject rule; bootstrap interval 0.076-0.102), then priced the served accept/review/decline policy including the analyst step, keeping the model and the versioned policy as separate artefacts.
- Measured the model's dependence on opaque external scores: removing them costs 0.024 AUC (paired 95% CI 0.020-0.029; 5-fold CV 0.025 +/- 0.003), as much as the whole relational-data lift.
- Shipped a FastAPI service (15 routes), Streamlit dashboard and Postgres audit trail linking every prediction to its model and policy version, with mandatory-reason human review.
- Built responsible-AI tooling: deterministic reason codes, SHAP, actionable-only counterfactuals, subgroup analysis (5 of 6 attributes flagged by the four-fifths screen, reported rather than hidden) and an independent validation layer that grades itself conservatively ("approved for demonstration only").
- Engineered delivery: 466 automated tests (81.6% coverage), CI with lint/type/Docker smoke jobs, lockfile-pinned container images, TLS reverse-proxy production stack; found and fixed Postgres/Linux portability defects before release.

## LinkedIn post (about 150 words)

I rebuilt a credit-risk notebook project into a platform - and the most useful part was learning what NOT to claim.

The original study used 1 of 8 tables, called a class-weighted score a "probability" (it was off by +0.31), and picked a 0.50 threshold because that is the library default.

What changed: all 8 tables engineered with leakage control, a calibrated model (bias -0.0003), a cost-based threshold, a versioned policy, an API, a dashboard and an audit trail.

What did not: hyperparameter tuning gave no real gain, calibration turned out unnecessary, and fairness checks flagged 5 of 6 attributes. I published all of it. The final verdict is "approved for demonstration only" - on purpose.

Biggest lesson: running it in Docker/Postgres surfaced bugs SQLite and Windows had hidden (JSON Infinity, path separators, a health check that could never fail).

Report + screenshots: [link]

#MachineLearning #CreditRisk #MLOps #ResponsibleAI

## One-page case study outline

1. **Problem** - an offline study that overstated what it had done (3 sentences).
2. **Approach** - verify the baseline first (reproduced to 16 decimals), then rebuild layer by layer.
3. **Key results** - the table in the executive report, section 1.
4. **Decisions that mattered** - no class weighting, out-of-fold calibration, paired-bootstrap selection, excluding demographic attributes (ADR-029).
5. **What went wrong and what it taught** - defects found while deploying; null results reported as such.
6. **Limits** - not production, no temporal validation, simulated economics and monitoring.
7. **Links** - demo (when published), executive PDF.
