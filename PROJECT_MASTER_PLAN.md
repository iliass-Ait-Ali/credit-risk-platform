# PROJECT MASTER PLAN — Credit Risk Decision Intelligence Platform (V2)

**Status of this document:** living plan. Every phase below has explicit deliverables and
acceptance criteria. Progress is tracked in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md);
design rationale in [DECISIONS.md](DECISIONS.md); honesty ledger in
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md); verdicts in [VALIDATION_MATRIX.md](VALIDATION_MATRIX.md).

Last updated: 2026-10-05.

> **Status: P0–P7 delivered (release v1.0.1).** Test suite 466 passing, lint and types
> clean, CI green, Docker + Postgres stack built and run. What is *not* done is listed
> explicitly at the end of [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) — the
> assistant's language-model path has never been exercised (no API key by choice), tuning
> covers LightGBM only, and there is a single baseline Alembic migration.

---

## 1. Current architecture (verified, not assumed)

Everything in this section was re-verified against the repository on 2026-08-19; nothing is
taken from the V0 documentation on trust.

```
data/raw/home-credit-default-risk/*.csv   8 Kaggle tables, ~2.6 GB on disk
        │
        │  only application_train.csv is ever read
        ▼
notebooks/01_EDA → 02_Preprocessing → 03_Modeling → 04_SHAP_Interpretability
        │            (all business logic lives in notebook cells)
        ▼
data/processed/X_{train,val,test}_scaled.csv   215,257 / 46,127 / 46,127 × 153
models/*.joblib                                6 fitted estimators
reports/{figures,results,evidence,tables}      V0 outputs + forensic-audit evidence
src/*.py                                       5 modules, imported by 1 notebook cell, largely dead
config.py                                      imported by nothing
```

**Verified facts**

| Fact | Value | How verified |
| --- | --- | --- |
| `application_train.csv` | 307,511 rows × 122 cols | loaded and counted |
| Positive rate | 0.080729 (24,825 / 307,511) | recomputed |
| `SK_ID_CURR` unique | yes | `nunique() == len()` |
| Frozen split | 215,257 / 46,127 / 46,127, 153 features | loaded |
| Split event rates | 0.080727 / 0.080734 / 0.080734 | recomputed |
| Champion artefact | `best_model.joblib` = `LGBMClassifier`, `class_weight='balanced'`, 300 trees, depth 6, lr 0.05 | introspected |
| Champion test ROC-AUC | **0.7711093656025646** | re-scored, matches V0 docs to 16 dp |
| Champion test PR-AUC / recall / precision / F1 | 0.253061 / 0.677766 / 0.179695 / 0.284074 | re-scored, exact match |
| KS / Gini | 0.407452 / 0.542219 | recomputed |
| Mean predicted score vs event rate (test) | **0.391976 vs 0.080734** (bias +0.311) | recomputed |
| Relational tables used by V0 | none | code inspection |
| Tests in V0 | none | no `tests/`, no test function anywhere |
| Version control | none (`.git` absent) | filesystem |

**Verified defects** (each becomes a work item below)

1. **Pre-split leakage.** `02_Preprocessing` computes imputation medians, the `DAYS_EMPLOYED`
   anomaly replacement and all `LabelEncoder` mappings on the *full* table (cells at
   `median()` / `fit_transform()`), and only *then* calls `train_test_split`. The `RobustScaler`
   is correctly fitted on train only. Measured impact (audit experiment, re-read here):
   test AUC 0.771109 → 0.770339 when redone leakage-free, i.e. **−0.00077**.
2. **Uncalibrated score presented as risk.** `class_weight='balanced'` inflates scores ~4.9×.
3. **Threshold 0.50** with no cost analysis.
4. **Failed tuning.** `RandomizedSearchCV` in `03_Modeling` raised on all 60 fits; the "tuned"
   model was never fitted, yet tuning is claimed as a delivered skill.
5. **Unused SMOTE artefact.** `X_train_balanced.csv` (475 MB) was written and never trained on.
6. **No reusable inference path.** No fitted pipeline is persisted; scoring a raw applicant
   requires re-running notebook cells in order.
7. **97% of the dataset unused.** 6 relational tables (~2.4 GB) never read.
8. **Dead/divergent `src/`.** `DataLoader.load_application_train` is called by a notebook but
   does not exist; `CREDIT_DURATION_YEARS` in `src/` disagrees with the notebook formula;
   `config.py` is imported by nothing.
9. **Documentation contradicts runtime** in ~10 places (see `reports/tables/documentation_vs_reality.csv`).

---

## 2. Target architecture

```
credit-risk-platform/
├── data/{raw,bronze,silver,gold}      immutable raw → typed parquet → applicant aggregates → model table
├── src/credit_risk/                   the platform package (config, data, validation, features,
│                                      pipelines, models, tuning, calibration, scorecard,
│                                      decisioning, explainability, fairness, monitoring,
│                                      governance, utils)
├── api/                               FastAPI serving layer (independent of any UI)
├── app/                               Streamlit dashboard (calls the API, holds no ML logic)
├── database/                          operational schema + migrations (audit trail)
├── tests/{unit,integration,model,e2e} the safety net
├── configs/                           YAML: experiment protocol, baseline, policy, costs
├── scripts/                           documented entry points
├── reports/                           baseline, validation, fairness, calibration, monitoring
├── model_cards/ validation_reports/   governance artefacts
├── infra/ .github/workflows/          Docker, compose, CI
└── notebooks/experiments/             exploration only; never the source of truth
```

Directories are created **when their phase lands**, not up front.

**Layering rule (enforced by review, later by import tests):**
`config → utils → data → validation → features → pipelines → models → calibration →
decisioning → explainability/fairness → governance → api → app`. No upward imports; no ML
logic in `api/` or `app/`.

---

## 3. Phase plan

Effort is wall-clock engineering estimate for a single implementer. "Depends" lists hard
prerequisites.

### P0 — Legacy verification, reproducibility, critical scientific defects

| # | Phase | Deliverables | Acceptance criteria | Depends | Effort |
| --- | --- | --- | --- | --- | --- |
| 1 | Baseline freeze | `scripts/reproduce_baseline.py`, `reports/baseline/baseline_metrics.{json,md}`, `configs/{experiment,baseline}.yaml`, `src/credit_risk/{config,utils,data,models.metrics}`, `tests/{unit,model}` | One command reproduces all six documented V0 metrics within 1e-9 **or** documents the discrepancy; artefact SHA-256 recorded; suite green | — | 1d |
| 1b | Legacy quarantine | `LEGACY_V0.md`, control docs | Every V0 artefact is labelled legacy/audit/dead; nothing overwritten | 1 | 0.5d |

### P1 — Data engineering, validation, reusable preprocessing

| # | Phase | Deliverables | Acceptance criteria | Depends | Effort |
| --- | --- | --- | --- | --- | --- |
| 2 | Data zones + relational features | DuckDB/Parquet bronze→silver→gold builders, `scripts/build_features.py`, `reports/feature_availability_matrix.csv` | Gold table rebuilt from raw by one command; peak RSS < 8 GB; every feature has a documented availability decision | 1 | 4d |
| 3 | Data validation | `src/credit_risk/validation/`, schema contracts, `tests/unit/test_schemas.py` | Invariant breaches fail tests, not prints; keys/dtypes/ranges/missingness/inf all covered | 2 | 1.5d |
| 4 | Reusable pipeline | Fitted sklearn `Pipeline`, persisted, `src/credit_risk/pipelines/` | A raw applicant record scores end-to-end without notebooks; fit statistics come from train only; reload parity test passes | 2,3 | 2d |

### P2 — Modelling

| # | Phase | Deliverables | Acceptance criteria | Depends | Effort |
| --- | --- | --- | --- | --- | --- |
| 5 | Experimental protocol | `configs/experiment.yaml` (done), split artefacts + digests | One canonical split; test set untouched during selection; OOT explicitly declared unavailable | 1 | 0.5d |
| 6 | Champion/challenger | Dummy, LR, scorecard, RF, XGB, CatBoost, LGBM on identical splits; comparison tables/plots | Full metric suite + bootstrap CIs per model; no winner declared on an overlapping CI without justification | 4,5 | 3d |
| 7 | Hyperparameter optimisation | Optuna study, persisted trials/plots/best params | Tuning runs on train/CV only; a null result is reported as a null result | 6 | 2d |
| 8 | Scorecard | Binning → WoE → IV → LR → points; `reports/scorecard/` | Score reproducible from published tables; compared fairly against ML | 4,5 | 2.5d |
| 9 | Calibration | Uncalibrated vs Platt vs isotonic; `reports/calibration/*` | Calibration fitted without test labels; final artefact contains the calibrated inference path; only then may output be called a probability | 6 | 1.5d |

### P3 — Decisioning, explanation, validation

| # | Phase | Deliverables | Acceptance criteria | Depends | Effort |
| --- | --- | --- | --- | --- | --- |
| 10 | Policy engine | `src/credit_risk/decisioning/`, versioned policy config | Model and policy are separate objects; every output labelled *simulated* | 9 | 1d |
| 11 | Threshold & cost lab | Threshold sweep, cost curves, sensitivity analysis | Chosen demo threshold has written rationale; costs configurable and labelled non-real | 10 | 1.5d |
| 12 | Explainability | Global SHAP + deterministic local reason codes | Reason codes derive from SHAP/scorecard only — never generated text | 9 | 2d |
| 13 | Counterfactual explorer | What-if recompute | Labelled non-causal, not advice | 12 | 1d |
| 14 | Fairness | Subgroup metrics + report + regression checks | No "the model is fair" claim; group sizes reported alongside every metric | 9 | 1.5d |
| 15 | Governance artefacts | Model card, data card, intended use, validation report | Every number auto-filled from evidence files | 9,14 | 1.5d |
| 16 | Independent validation | Verdict matrix generator | Conservative global verdict; a missing capability reads NOT AVAILABLE, never PASS | 9–15 | 1.5d |

### P4 — Serving

| # | Phase | Deliverables | Acceptance criteria | Depends | Effort |
| --- | --- | --- | --- | --- | --- |
| 17 | FastAPI | `/health,/ready,/model,/predict,/predict/batch,/explain,/policy/simulate,/model-card` | Invalid payloads are rejected, never silently scored; every response carries model/policy versions | 4,9,10,12 | 2d |
| 18 | Operational DB | schema + migrations for predictions, decisions, reviews, versions | Every prediction persists an audit record traceable to model+policy version | 17 | 2d |
| 19 | Human review | Override workflow with mandatory reason | Overrides captured with reviewer/timestamp/before/after/reason | 18 | 1d |
| 20 | Dashboard | 12 screens over the API | No ML logic in the UI; simulated data labelled as such | 17,18 | 4d |

### P5 — Engineering discipline

| # | Phase | Deliverables | Acceptance criteria | Depends | Effort |
| --- | --- | --- | --- | --- | --- |
| 21 | Testing | unit/feature/pipeline/model/scorecard/policy/API/DB/e2e | No component is "done" without tests; e2e covers raw → API response → audit row | all | continuous |
| 22 | CI | GitHub Actions: lint, types, fast tests, model regression, API tests | Green on push; heavy training excluded from the fast lane | 21 | 1d |
| 23 | MLflow + registry | Tracked runs, versioned models, lifecycle stages | The scorer loads a *registered version*, never a bare `best_model.joblib` | 6,9 | 1.5d |
| 24 | Lineage/versioning | raw → features → run → model → calibration → policy → prediction | A prediction resolves to the exact artefacts that produced it | 23 | 1d |
| 25 | Monitoring | data quality, PSI drift, score drift, performance, fairness, service health | Historical-evaluation vs simulated-operational strictly separated | 18,23 | 2d |
| 26 | Drift simulation | Controlled perturbations | Monitoring detects each injected shift; output labelled DRIFT SIMULATION | 25 | 1d |

### P6 — Delivery

| # | Phase | Deliverables | Acceptance | Depends | Effort |
| --- | --- | --- | --- | --- | --- |
| 28 | Docker/compose | API + app + Postgres + MLflow, healthchecks, `.env.example` | `docker compose up --build` starts the stack | 17,18,20,23 | 1.5d |
| 29 | Performance | timings, memory, latency, throughput, artefact sizes | Bottlenecks measured before optimising | 28 | 1d |
| 30 | Security basics | input validation, upload limits, secret hygiene, no stack traces | Documented pickle/joblib risk | 17,20 | 0.5d |
| 31–32 | Final comparison + before/after | Definitive table across all model families | Every "after" claim maps to a verified artefact | all | 1d |
| 33–35 | Report, README, demo mode | Modernisation report (Part B), README, `make demo` | Only real screenshots, real metrics, real test output | all | 3d |

### P7 — Optional

| # | Phase | Acceptance |
| --- | --- | --- |
| 27 | GenAI analyst | Operates on retrieved structured evidence only; no lending decisions; unavailable ⇒ says unavailable |

---

## 4. Risks

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Relational feature build exhausts RAM (2.4 GB CSV → wide aggregates) | High | Blocks P1 | DuckDB out-of-core SQL, Parquet, chunked profiling, benchmarked |
| Relational features add little AUC over `EXT_SOURCE_*` | Medium | Weakens the P1 narrative | Report the honest delta; the engineering is the deliverable, not the lift |
| Fixing leakage lowers headline AUC | Certain (−0.0008 measured) | Cosmetic | Publish both numbers side by side; never re-tune to hide it |
| Calibration collapses recall at 0.50 | Certain (measured: recall 0.678 → 0.015) | Misreads as regression | The threshold moves with the calibration; that is what Phase 11 is for |
| Python 3.13 vs pinned V0 requirements | Occurred | Confusing setup | Single `pyproject.toml`; V0 pins archived as legacy |
| Scope (35 phases) | High | Half-built system | Strict P0→P7 ordering; nothing marked done without tests + evidence |
| No real production data | Certain | Limits monitoring/OOT claims | Label simulated components everywhere; record in KNOWN_LIMITATIONS |

---

## 5. Definition of done

The chain below must run and be evidenced end to end:

```
raw → validated → relational features → reproducible dataset → leakage-safe pipeline →
model development → champion/challenger validation → calibration → simulated policy →
explanation → fairness/validation → versioned model → FastAPI → application →
database audit trail → automated tests → CI → registry → monitoring → deployable demo
```

Not done because notebooks run, a dashboard opens, AUC went up, or a Dockerfile exists.
