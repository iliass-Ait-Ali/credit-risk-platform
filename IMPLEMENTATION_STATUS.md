# IMPLEMENTATION STATUS

Statuses: `NOT_STARTED` · `IN_PROGRESS` · `IMPLEMENTED` (code exists) · `TESTED` (automated
tests cover it) · `VERIFIED` (outputs checked against acceptance criteria) · `BLOCKED` · `DEFERRED`.

**Nothing is marked `IMPLEMENTED` merely because code exists, and nothing reaches `VERIFIED`
without an evidence file committed under `reports/`.**

Last updated: 2026-10-05. Test suite: **466 passing** (446 fast + 20 slow, 81.6% line+branch coverage on the fast lane, plus the Docker smoke). Lint and types clean across 61 modules.

---

## P0 — Legacy verification & reproducibility

| Task | Status | Evidence |
| --- | --- | --- |
| Recursive repository inspection | VERIFIED | `PROJECT_MASTER_PLAN.md` §1 |
| Independent verification of audit claims | VERIFIED | all six headline metrics re-derived |
| Canonical protocol + baseline configs | TESTED | `tests/unit/test_config.py` |
| `config`, `utils`, `data.legacy`, `models.metrics` | TESTED | `tests/unit/test_metrics.py` |
| `scripts/reproduce_baseline.py` | VERIFIED | `reports/baseline/baseline_report.md` — PASS, exact to 16 dp |
| Artefact provenance (SHA-256) | VERIFIED | `reports/baseline/baseline_metrics.json` |
| V0 challengers re-scored on the same split | VERIFIED | baseline report §6 |
| Miscalibration recorded as a defect | VERIFIED | mean score 0.3920 vs event rate 0.0807 |
| Legacy quarantine | IMPLEMENTED | `LEGACY_V0.md` |
| Packaging, lint, type config | VERIFIED | `ruff` + `mypy` clean |

## P1 — Data engineering

| Task | Status | Evidence |
| --- | --- | --- |
| Raw-table declarations | TESTED | `tests/unit/test_raw_tables.py` |
| Bronze zone (8 tables) | VERIFIED | 58,489,893 rows, 2.50 GB → 0.52 GB |
| Grain & referential integrity | VERIFIED | every declared key PASS; 9 FK checks |
| DuckDB vs pandas benchmark | VERIFIED | ADR-011 — 51× faster, 26× lighter |
| Silver: 6 history blocks, 87 features | VERIFIED | `reports/data/silver_report.md` |
| Feature formula tests | VERIFIED | 31 closed-form assertions; caught the `greatest()` NULL bug |
| Gold table + history indicators | VERIFIED | 307,511 × 235; scoring twin at 234 |
| `feature_availability_matrix.csv` | VERIFIED | 108 declared → 107 kept, 1 dropped on measured evidence |
| Data contracts + runner | VERIFIED | `reports/validation/data_validation.md` — 246 checks, 0 fail |
| Leakage-safe fitted pipeline | VERIFIED | `tests/unit/test_preprocessing.py` — leakage and train/serve-skew guards |

## P2 — Modelling

| Task | Status | Evidence |
| --- | --- | --- |
| Canonical split artefact | VERIFIED | `reports/validation/splits.md` — 215,258 / 46,127 / 46,126 |
| Champion/challenger | VERIFIED | `reports/models/benchmark.md` — post-remediation LightGBM, 229 features, test 0.780722. The 7-model field was benchmarked before the feature-policy retrain (commit 8beda06); only LightGBM was retrained afterwards |
| Paired-bootstrap selection | VERIFIED | corrected a rule that was picking the wrong model |
| WoE/IV scorecard | VERIFIED | `reports/scorecard/scorecard_report.md` — test 0.7486, 15 features |
| Calibration comparison | VERIFIED | `reports/calibration/` — out-of-fold selection chose *no* calibrator |
| Hyperparameter optimisation | VERIFIED | `reports/tuning/tuning_report.md` — 25 Optuna trials; CV gain (+0.0094) did not transfer to validation (-0.0016), overfitting gap fell 0.0794 → 0.0275; champion unchanged |

## P3 — Decisioning, explanation, validation

| Task | Status | Evidence |
| --- | --- | --- |
| Policy engine (bands, versioned) | TESTED | `tests/unit/test_decisioning.py` |
| Threshold & cost lab | VERIFIED | `reports/decisioning/` — 0.0970, 36.3% cheaper than 0.50 |
| Sensitivity analysis | VERIFIED | `reports/decisioning/sensitivity.csv` |
| Global + local explainability | VERIFIED | `reports/explainability/report.md` |
| Deterministic reason codes | VERIFIED | determinism asserted in tests and at the API |
| Counterfactual explorer | TESTED | `tests/unit/test_counterfactual.py` — actionable features only, derived features recomputed, output labelled non-causal |
| Fairness subgroup analysis | VERIFIED | `reports/fairness/` — 5 of 6 attributes flagged |
| Governance artefacts | VERIFIED | `model_cards/` — generated from evidence, not typed |
| Independent validation layer | VERIFIED | `validation_reports/` — conservative verdict matrix |

## P4 — Serving

| Task | Status | Evidence |
| --- | --- | --- |
| FastAPI service (14 endpoints) | VERIFIED | `tests/e2e/test_api.py` — rejection-heavy; adds /review, /audit, /registry, /counterfactual, /analyst |
| Dashboard (14 screens) | IMPLEMENTED | `app/dashboard.py` — reads evidence files only |
| Operational database | TESTED | `database/models.py` — 9 tables; every prediction links to its model and policy version; payload digest stored, payload never |
| Human-in-the-loop review | TESTED | `POST /review` — reviewer, timestamp, before/after and a mandatory reason, validated at three layers |

## P5 — Engineering discipline

| Task | Status | Evidence |
| --- | --- | --- |
| Test suite | VERIFIED | **466 tests** across unit / integration / model / e2e |
| CI workflow | IMPLEMENTED | `.github/workflows/ci.yml` — fast lane + manual data lane |
| Monitoring framework | VERIFIED | `reports/monitoring/` — numeric PSI, categorical PSI, data quality |
| Drift simulation | VERIFIED | 5 perturbations, all detected (after adding categorical PSI) |
| MLflow tracking + registry | VERIFIED | `reports/registry/registry_report.md` — 10 MLflow runs tracked (earlier runs retained), 1 version registered after the post-remediation retrain, exactly one champion enforced in-transaction |
| Artefact lineage | IMPLEMENTED | every stage manifest carries input/output digests |

## P6 — Delivery

| Task | Status | Evidence |
| --- | --- | --- |
| Production stack (`docker-compose.prod.yml`, Caddy TLS + basic auth) | VERIFIED locally | `DEPLOY.md` - run 2026-10-05 with a self-signed certificate: 401 without credentials, `/healthz` open, API under `/api`, Streamlit websocket through the proxy, smoke test passes. **Not deployed to a public host** and Let's Encrypt not exercised |
| Public demo image (`Dockerfile.demo`, `render.yaml`) | VERIFIED locally + CI | single container, API not exposed, audit resets on restart; **not deployed to a host yet** |
| Docker + compose | VERIFIED | built and run 2026-10-05 on Docker 29.7: Postgres 16 + Alembic + API + dashboard; `scripts/docker_smoke.py` passes, and the audit row survives an API + Postgres restart |
| Performance & resource notes | IMPLEMENTED | timings and peak RSS in every manifest |
| Security basics | IMPLEMENTED | input validation, no stack traces, non-root image, external secrets |
| Final model comparison | VERIFIED | `reports/final/model_comparison.csv` |
| Before / after | VERIFIED | `reports/final/before_after.md` — 28 of 28 claims evidenced |
| Modernisation report (Part B) | VERIFIED | `reports/final/MODERNISATION_REPORT.md` and `reports/FINAL_PROJECT_REPORT_PART_B.docx` — 17 chapters, 20 tables, 5 figures |
| README | VERIFIED | rewritten from evidence |
| Demo mode | VERIFIED | `make demo` — deterministic, runs end to end |

## P7 — Optional

| Task | Status | Evidence |
| --- | --- | --- |
| GenAI credit-risk analyst | TESTED | `tests/unit/test_assistant.py` — refusal-first, retrieval-second, generation-last; answers 'unavailable' rather than improvising |

---

## What is genuinely not done

Stated plainly rather than buried in a status table:

1. **The assistant's language-model path is unexercised.** No `ANTHROPIC_API_KEY` was
   configured, so every answer in this repository was produced in evidence-only mode. The
   generation branch is written and its prompt is asserted in tests, but it has not run.
2. **Only LightGBM has a declared tuning space.** The Optuna module supports more, but the
   study covered one family.
3. **The Alembic migration wraps `create_all`.** It is applied and verified on Postgres, but
   there is a single baseline revision; future schema changes need real incremental revisions.

Closed by the 2026-10-05 Docker run (and the defects it surfaced): the image builds, the Postgres
path works (Postgres rejects the policy's `Infinity` band edge, which SQLite had silently
accepted - fixed in `database/repository.py`), artefact paths in reports were written with
Windows backslashes and broke the Linux container (now POSIX), and `/ready` returned HTTP 200
while not ready, so the container healthcheck could not fail (now 503).

None of these appear as satisfied claims anywhere in the generated reports. The before/after
table lists only claims backed by a committed artefact, and the validation matrix reads
`NOT ASSESSED` where evidence is absent.
