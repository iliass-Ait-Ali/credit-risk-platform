<!-- Phase 34. Every number below is read from a committed evidence file under reports/. -->

# Credit Risk Decision Intelligence Platform

An end-to-end credit-risk ML system built on the public **Home Credit Default Risk**
dataset: relational feature engineering, data contracts, leakage control, champion/challenger
modelling, a traditional scorecard, calibration, cost-based decisioning, explanation, subgroup
analysis, governance artefacts, a FastAPI service, a dashboard, monitoring and CI.

> **Demonstration platform.** Not connected to any lender. Every decision it produces is
> *simulated* and must never be used for a real credit decision. The model predicts
> **probability of early payment difficulty**, not a Basel probability of default.

**Live demo:** not published yet - the public demo image and hosting steps are ready (see
[DEPLOY.md](DEPLOY.md)). Screenshots of the running dashboard:

| Executive overview | Applicant decision |
| --- | --- |
| ![Executive overview](reports/screenshots/01_overview.png) | ![Applicant decision](reports/screenshots/02_applicant_decision.png) |

More in [reports/screenshots/](reports/screenshots/).

---

## What it does

```
raw Kaggle CSV  ->  bronze (typed Parquet)  ->  silver (applicant history)  ->  gold
                                                                                 |
                    data contracts  <-  canonical split  <-  leakage matrix  <---+
                                                |
        champion/challenger  ->  calibration  ->  threshold & policy  ->  explanation
                                                |
                       FastAPI  ->  dashboard  ->  monitoring  ->  governance verdict
```

## Headline results

| | Legacy V0 | This platform |
| --- | ---: | ---: |
| Tables used | 1 of 8 | **8 of 8** (58.5 M rows) |
| Model inputs | 153 | **229** (235-column gold table; 87 relational + 20 derived + 6 history indicators; sex, age and family status excluded from the model) |
| Test ROC-AUC | 0.771109 | **0.780722** |
| Calibration bias | +0.311 (score called a "probability") | **−0.0003** |
| Decision threshold | 0.50 (scikit-learn default) | **0.0970** (expected-cost minimum of a binary reject rule; bootstrap 95% interval 0.076–0.102) |
| Reusable inference path | none | persisted pipeline, scores a raw applicant |
| Tests | 0 | **466** |
| Leakage analysis | none | 108 features assessed, 1 dropped on measured evidence |

The V0 baseline is reproduced *exactly* (all six documented metrics to 16 decimal places)
before anything is compared against it — see `reports/baseline/baseline_report.md`.

## Quickstart (5 minutes)

```bash
pip install -e ".[dev,explain]"

# Verify the legacy baseline reproduces (~20 s, needs data/processed + models)
make reproduce-baseline

# Build the feature store and run the whole pipeline (~25 min)
make pipeline

# See it work
make demo
```

Then:

```bash
make api         # http://localhost:8000/docs
make dashboard   # http://localhost:8501
```

or the whole stack:

```bash
cp .env.example .env    # set POSTGRES_PASSWORD
docker compose up --build
```

## CrediFlow customer portal

A customer-facing loan application built on this platform: landing page, four-step
application, decision (approved / declined with reasons / under review), offer signing, loan
dashboard with a full amortisation schedule and simulated repayments. React + TypeScript
(`frontend/`), served by the same FastAPI process (`/v1`).

```bash
make application-model   # train the form-only risk model (needs data/gold; ~10 s)
make portal-install      # npm ci
make portal              # build the UI and serve everything on http://localhost:8000
```

It is a **simulation**: no credit bureau, identity check or money. Decisions come from written
affordability rules first; a risk model trained only on the form's own inputs then prices the
offer or refers the riskiest 8% to a person. It never declines on its own, because at 0.60
test ROC-AUC it cannot justify it. Why the V1 champion could not be used, and the rest of the
caveats, are in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) section 8 and
[frontend/README.md](frontend/README.md). Model evidence: `reports/application_model/metrics.md`.

## Commands

| Command | Phase | What it produces |
| --- | --- | --- |
| `make reproduce-baseline` | 1 | `reports/baseline/` — the frozen V0 record |
| `make bronze` | 2.1 | `data/bronze/` — 2.50 GB CSV → 0.52 GB Parquet |
| `make silver` | 2.2 | `data/silver/` — 87 applicant-level history features |
| `make gold` | 2.4 | `data/gold/` — the 235-column model table |
| `make validate` | 3 | `reports/validation/` — 246 contract checks |
| `make splits` | 5 | the canonical 70/15/15 assignment |
| `make train` | 6 | `reports/models/benchmark.md` — 7 models compared |
| `make scorecard` | 8 | `reports/scorecard/` — WoE/IV tables and points |
| `make calibrate` | 9 | `reports/calibration/` — method chosen out-of-fold |
| `make threshold` | 10–11 | `reports/decisioning/` — cost-optimal threshold + policy |
| `make explain` | 12, 14 | `reports/explainability/`, `reports/fairness/` |
| `make monitor` | 25–26 | `reports/monitoring/` — drift + labelled simulation |
| `make tune` | 7 | `reports/tuning/` — Optuna study, null results reported as null |
| `make register` | 18, 23 | operational database + MLflow tracking + registry |
| `make governance` | 15–16 | `model_cards/`, `validation_reports/` |
| `make report` | 31–33 | before/after, modernisation report, Word Part B |
| `make check` | 21 | lint + types + fast tests |

## Layout

```
src/credit_risk/       the platform package
  config/              paths and the typed experiment protocol
  data/                bronze builder, raw-table declarations, legacy V0 access
  features/            declarative feature specs, silver aggregates, gold join
  validation/          data contracts and their runner
  pipelines/           canonical splits, leakage-safe preprocessing
  models/              candidates and the one canonical metric suite
  calibration/         Platt, isotonic and honest out-of-fold selection
  scorecard/           WoE, IV, point scaling
  decisioning/         policy engine, threshold and cost lab
  explainability/      SHAP + deterministic reason codes
  fairness/            subgroup measurement
  tuning/              Optuna search spaces and the acceptance rule
  monitoring/          PSI, categorical PSI, data quality, drift simulation
  governance/          independent validation verdicts, MLflow + registry
  assistant/           retrieval-first analyst with refusal guardrails
api/                   FastAPI service (no ML logic), 14 endpoints
app/                   Streamlit dashboard (reads evidence files only), 14 screens
database/              operational schema + audit trail (SQLite / Postgres)
scripts/               one entry point per phase
tests/{unit,integration,model,e2e}
reports/               every number this README cites
```

Control documents: [PROJECT_MASTER_PLAN.md](PROJECT_MASTER_PLAN.md) ·
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) · [DECISIONS.md](DECISIONS.md) ·
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) · [VALIDATION_MATRIX.md](VALIDATION_MATRIX.md) ·
[LEGACY_V0.md](LEGACY_V0.md)

## Things this project deliberately does *not* claim

This is the part worth reading.

- **It is not a probability of default.** The label is late payment on an early instalment.
  The wording "probability of payment difficulty" is used everywhere on purpose.
- **There is no out-of-time validation.** The public release carries only *relative* day
  offsets, so applications cannot be ordered on a calendar. A simulated date split would
  manufacture a claim the data cannot support, so none exists.
- **The model is not certified fair.** Subgroup metrics are published and five of six
  attributes trip the four-fifths screen. Fairness criteria are mutually incompatible when
  base rates differ; the project measures and publishes, and stops there.
- **The economics are invented.** The cost matrix that produces the 0.0970 threshold is
  configurable and fictional; the sensitivity of the answer to that assumption is published
  next to it. The 0.0970 optimum belongs to a binary reject rule (bootstrap 95% interval
  0.076–0.102). The three-action policy actually served is costed separately in
  `reports/decisioning/threshold_report.md` §5: under simulated review assumptions it costs
  more than the binary rule, and a better threshold pair is reported but not served.
- **About 2.4 AUC points rest on three opaque scores.** Refitting without the `EXT_SOURCE_*`
  inputs costs −0.0242 validation AUC (paired 95% CI −0.0290 to −0.0197; 5-fold CV
  −0.0251 ± 0.0026), the same order as the whole relational-history lift. Their construction is
  undocumented. See `reports/ablation/ablation.md`.
- **Monitoring is simulated.** There is no production traffic. Drift is measured on held-out
  data and on deliberate, labelled perturbations.
- **Calibration turned out to be unnecessary** — and the platform says so. Trained without
  class weighting, the champion is already calibrated; isotonic *looked* better in-sample and
  had the worst log-loss on test, so the honest answer was to add no calibrator at all.
- **Hyperparameter tuning produced no measurable gain.** The cross-validated improvement did
  not transfer to validation. It did cut the overfitting gap by about two thirds (0.0794 to
  0.0275), which is a different claim and is reported as one. The champion was not swapped.

Full ledger: [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

## Reproducibility

Seed 42 throughout. Every stage writes a JSON manifest with SHA-256 digests of its inputs and
outputs, and every report is regenerated from those manifests — no number in any document is
typed by hand. `make reproduce-baseline` exits non-zero if the frozen V0 metrics move by more
than 1e-9.

## Status

**Governance-aware educational prototype.** Approved for demonstration only.
Not approved for real credit decisions — see `validation_reports/MODEL_VALIDATION_REPORT.md`.

---

## Reports

| Document | What it is |
| --- | --- |
| `reports/FINAL_PROJECT_REPORT.docx` / `.pdf` | **Part A** — forensic audit of the legacy system |
| `reports/FINAL_PROJECT_REPORT_PART_B.docx` | **Part B** — modernisation report, generated from evidence |
| `reports/final/MODERNISATION_REPORT.md` | the same content in Markdown |
| `reports/final/before_after.md` | every "after" claim mapped to the artefact that proves it |
| `model_cards/MODEL_CARD.md` | governance artefact, generated from evidence |
| `validation_reports/MODEL_VALIDATION_REPORT.md` | the independent verdict matrix |

_The original V0 project documentation is preserved in [LEGACY_V0.md](LEGACY_V0.md) and the
`reports/` tree._
