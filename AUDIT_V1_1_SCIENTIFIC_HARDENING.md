# AUDIT V1.1 — Scientific Hardening

**Credit Risk Decision Intelligence Platform — forensic audit of the current repository**

| | |
| --- | --- |
| Audited commit | `fb47274` on `main` (working tree clean before and after the audit) |
| Audit date | 2026-10-06 |
| Scope | everything outside `legacy_v0/` (not touched) |
| Method | read code, configs, generated evidence and tests; re-loaded the frozen artefacts and recomputed headline metrics; ran the fast and slow test lanes, ruff and mypy; ran four small *indicative* experiments (Appendix B) |
| Status | **DEMONSTRATION ONLY — NOT APPROVED FOR REAL CREDIT DECISIONS.** Nothing in this audit changes that. |
| Changes made to the project | this file only |

Severity scale: **CRITICAL** (invalidates a headline result) · **HIGH** (a claim is wrong or a core protocol step is missing) · **MEDIUM** (weakens rigour or reproducibility; fixable without changing conclusions) · **LOW** (polish).
Effort scale: **S** < ½ day · **M** ½–1½ days · **L** 2–4 days (single developer, including re-running and regenerating evidence).

---

## 1. Executive verdict

**The headline numbers are real. Several of the claims built around them are stronger than the evidence.**

I re-loaded the frozen artefacts and recomputed the headline metrics from the gold table and the canonical split. Every one of them reproduces: validation AUC 0.782481, test AUC 0.780722, Brier 0.066402, calibration bias −0.000317, scorecard AUC 0.748590, cost at 0.0970 = 0.4951 (validation) / 0.4930 (test). The test suite is genuinely green (446 fast + 20 slow = 466), ruff and mypy are clean, coverage is 81.63 %, and CI is green on `HEAD`. Feature leakage control on the *engineered* features is real and measured, the calibration protocol is the best-executed part of the project, and the repository is unusually honest about what it is not.

**I found no CRITICAL issue.** I found **eight HIGH issues**, all of them about *what the project is entitled to claim*, not about whether the numbers are wrong:

1. The seven-model benchmark was run **before** the feature policy; after it, only LightGBM was retrained. The serving champion was never chosen on the deployable feature set. (My indicative check says LightGBM would very probably still win — the gap is protocol, not result.)
2. The "tuned" LightGBM artefact is **not the configuration the study evaluated** (`subsample_freq=1` was fixed during the trials and silently dropped when the winner was refitted), and under the project's own paired-bootstrap rule (ADR-019) baseline and tuned are *not* tied.
3. The historical test split is a **contaminated reporting holdout**, yet several generated documents still say it was "scored once" / "played no part", and the README, model card and showcase call the numbers simply "Test".
4. **No EXT_SOURCE ablation exists.** Indicatively, removing the seven EXT_SOURCE-dependent inputs costs −0.024 validation AUC, which is as large as the whole relational-data lift (+0.026) the project advertises.
5. "Sex, age and family status are **excluded from the model**" is true of the columns and false of the information: `EMPLOYED_LIFE_RATIO` is literally `DAYS_EMPLOYED / DAYS_BIRTH`, and age is recoverable from the 229 serving inputs with R² = 0.966 (gender with AUC 0.90).
6. The component named **"independent validation" reads developer-generated JSON and converts it to verdicts**; some of its PASS rules are vacuous.
7. The **full-data CI lane and CONTRIBUTING reference two scripts that do not exist** (`run_pipeline.py`, `validate_release.py`), and `make pipeline` would retrain the whole field and could change the champion.
8. The 3-action policy actually served (ACCEPT / REVIEW / DECLINE) is **never costed**; the "36.3 % cheaper" claim belongs to a different, binary rule.

Of the ten concerns in the brief, **six are confirmed (A, B, C, F, H, I)**; **D (threshold) is not confirmed as stated** — the holdout is not used to optimise the threshold, though other threshold problems exist; **E (calibration) is supported by the evidence** and is the strongest part of the project; **G (fairness) rests on a premise that is already partly addressed** — V2 measures far more than flag rates — though real gaps remain; **J (monitoring) is correctly labelled SIMULATED** but has a different defect (inconsistent perturbations). Details in §8–§16.

---

## 2. Current architecture

```
Kaggle zip ─▶ raw CSV (2.50 GB, 8 tables, 58,489,893 rows)
          ─▶ bronze  Parquet (faithful copy, sentinels counted not altered)         [DuckDB]
          ─▶ silver  87 applicant-level history features, 6 blocks, SQL generated from FeatureSpec objects
          ─▶ gold    307,511 × 235 (+ 6 HAS_*_HISTORY indicators)  ──▶ 246 data-contract checks
                      │
 configs/feature_policy.yaml (v1) removes CODE_GENDER, DAYS_BIRTH, AGE_YEARS, NAME_FAMILY_STATUS ─▶ 229 model inputs
                      │
 canonical split 70/15/15 stratified, seed 42 (215,258 / 46,127 / 46,126)
                      │
 sklearn Pipeline (ColumnAligner → NumericGuard/NormaliseMissing/encoder → LGBMClassifier)   no class weighting
                      │
 CalibratedModel(pipeline, IdentityCalibrator)    ◀── calibration compared out-of-fold on validation: identity chosen
                      │
 policy-v1: review ≥ 0.0970, decline ≥ 0.1940 (2× multiplier), cost-optimal threshold chosen on validation
                      │
 FastAPI (15 routes) ─▶ SQLite/Postgres audit trail ─▶ Streamlit (5 sections, reads evidence files only)
 SHAP + template reason codes · actionable-only counterfactuals · subgroup metrics · PSI monitoring (simulated)
 MLflow + `model_versions` registry · model/data cards · "independent validation" verdict matrix
 Docker (dev compose, Caddy+Postgres prod compose, single-container demo image) · GitHub Actions CI
```

### Inventory against the 25-point checklist

| # | Item | Where | Verified state |
| ---: | --- | --- | --- |
| 1 | Repository structure | `src/credit_risk/` (13 sub-packages, ~10 k lines), `api/`, `app/`, `database/`, `scripts/` (26), `tests/{unit,integration,model,e2e}`, `reports/`, `legacy_v0/` | clean, matches README layout |
| 2 | Git status | `main`, clean, 18 commits | verified; unchanged by this audit |
| 3 | Branch / commit | `main` @ `fb47274` | verified |
| 4 | Model artefacts | `artifacts/models/*.joblib` (10) | only `lightgbm_calibrated.joblib` is committed; the rest are git-ignored |
| 5 | Evidence | `reports/**`, `model_cards/`, `validation_reports/` | consistent with artefacts except where §7 lists exceptions |
| 6 | Training pipeline | `scripts/train_models.py`, `models/candidates.py`, `pipelines/preprocessing.py` | train-only fitting verified in code |
| 7 | Data pipeline | `data/bronze.py`, `features/{specs,silver,gold,application}.py` | sound; see strengths |
| 8 | Feature definitions | declarative `FeatureSpec` (108 engineered) | strong; raw application columns not covered (V-4) |
| 9 | Feature policy | `configs/feature_policy.yaml` v1 | removes 4 columns, not the information (F-1) |
| 10 | Scorecard | `scorecard/{woe,model}.py` | fit on train only; 15 features, test AUC 0.7486 |
| 11 | Calibration | `calibration/calibrate.py`, `scripts/calibrate_model.py` | out-of-fold selection; identity chosen |
| 12 | Threshold / policy | `decisioning/{threshold,policy}.py`, `configs/policy.yaml`, `artifacts/policy/policy-v1.json` | chosen on validation (T-1…T-4) |
| 13 | Explainability | `explainability/{shap_explainer,reasons,counterfactual}.py` | deterministic; coverage 31.4 % raw (X-1) |
| 14 | Fairness / subgroup | `fairness/subgroups.py` | richer than the brief assumed; no CIs except flag rate, no before/after (F-2, F-3) |
| 15 | API | `api/` — 15 routes | no in-app authentication |
| 16 | Dashboard | `app/dashboard.py` — 5 sections | docs say 9 or 14 "screens" (D-1) |
| 17 | Database / audit | `database/` — 9 tables, Alembic baseline | verified on Postgres in Docker smoke; unit tests use SQLite |
| 18 | Registry | MLflow (SQLite) + `model_versions` | version id differs from model card (G-3) |
| 19 | Monitoring | `monitoring/drift.py` | PSI numeric + categorical + score + data quality; simulations labelled (M-1) |
| 20 | Tests | 466 (446 fast + 20 slow) | all pass |
| 21 | CI | `.github/workflows/ci.yml` | fast lane green; full-data lane broken (EN-1) |
| 22 | Docker | `Dockerfile`, `Dockerfile.demo`, `docker-compose{,.prod}.yml` | CI builds and smoke-tests them |
| 23 | Documentation | README, DECISIONS (29 ADRs), KNOWN_LIMITATIONS, IMPLEMENTATION_STATUS, VALIDATION_MATRIX, cards | extensive; drift listed in §7 |
| 24 | Known limitations | `KNOWN_LIMITATIONS.md` | honest and mostly accurate; two stale bullets (D-3) |
| 25 | ADRs | `DECISIONS.md` ADR-001…029 | "Pending decisions" table is stale (D-3) |

---

## 3. Current verified metrics

"Documented" is what the repository says; "Re-verified" is what I obtained by loading the artefact and recomputing it.

### 3.1 Baseline configuration

| Item | Value | Source |
| --- | --- | --- |
| Labelled applicants | 307,511; event rate 0.080729 | splits.json; re-verified |
| Raw tables / rows | 8 / 58,489,893 (includes 48,744 unlabelled `application_test` rows) | bronze_manifest.json |
| Gold table | 307,511 × 235 | re-verified |
| Model inputs | **229** = 235 − `SK_ID_CURR` − `TARGET` − 4 policy exclusions | re-verified from the pickled `ColumnAligner` |
| Excluded features | `CODE_GENDER`, `DAYS_BIRTH`, `AGE_YEARS`, `NAME_FAMILY_STATUS` (feature-policy-v1) | verified absent from the model |
| Serving family | LightGBM, `gbdt` | verified |
| Hyper-parameters | `n_estimators=400, learning_rate=0.05, max_depth=6, num_leaves=31, subsample=0.8, colsample_bytree=0.8, min_child_samples=20, reg_alpha=0, reg_lambda=0, class_weight=None, random_state=42` | verified. **`subsample_freq=0`, so `subsample=0.8` is inert (no bagging)** — EN-8 |
| Calibration | `IdentityCalibrator` (artefact named `lightgbm_calibrated`) | verified |
| Model version | `97aa2ae684da…` (model card, runtime manifest) **and** `34cc075c2c01…` (registry, benchmark) — different ids for the same champion | G-3 |
| Policy version | `policy-v1`: review 0.0970, decline 0.1940, bands at 0.0485 / 0.097 / 0.194 | verified |
| Split | stratified 70/15/15 on `SK_ID_CURR`, seed 42 → 215,258 / 46,127 / 46,126 | verified |
| Seeds | split 42; LightGBM 42; Optuna TPE 42; CV 42; bootstrap 42 | code |
| Training rows | train split only (the champion is not refitted on train+validation) | MS-5 |

### 3.2 Metric ledger

| Claim | Documented | Re-verified | Verdict |
| --- | --- | --- | --- |
| Validation ROC-AUC | 0.782481 | 0.782481 | ✔ |
| Test ROC-AUC | 0.780722 | 0.780722 | ✔ |
| Train ROC-AUC / gap | 0.861903 / 0.0794 | 0.861903 / 0.0794 | ✔ |
| Test Brier | 0.066402 | 0.066402 | ✔ |
| Calibration bias (test / val) | −0.000317 / −0.001339 | identical | ✔ (the headline is the *test* value; validation is 4× larger) |
| Test ECE / MCE | 0.003964 / 0.0138 | not recomputed | accepted (same code path) |
| Cost-optimal threshold | 0.0970 | cost 0.495090 (val) / 0.493019 (test) reproduced | ✔ but see T-2: bootstrap 95 % interval **[0.076, 0.102]** |
| "36.3 % cheaper than 0.50" | 36.3 % | val 0.4951 vs 0.7775 → 36.3 %; test 0.4930 vs 0.7751 → 36.4 % | ✔ for the *binary* rule only (T-1) |
| Scorecard test AUC | 0.7486 | 0.748590 | ✔ (but `model_comparison.csv` says 0.748558 — D-4) |
| Tuned LightGBM gap | 0.0275 | train 0.808374 / val 0.780864 → 0.0275 | ✔ numerically; ✘ not the evaluated configuration (MS-2) |
| 307,511 applicants; 8 tables; 58.5 M rows | as stated | ✔ | ✔ |
| 229 inputs | 229 | 229 | ✔ |
| Tests | 466 | 446 + 20 = 466, all pass | ✔ |
| Coverage | 81.6 % | 81.63 % (fast lane; `scripts/` and `app/` excluded from the measurement) | ✔ with caveat EN-3 |
| Lint / types | clean / clean | ruff: all passed; mypy: 61 files, no issues | ✔ |
| CI | green | last two runs on `main` green (two earlier runs cancelled by the concurrency rule) | ✔ |
| Data contracts | 246 PASS | 246 PASS / 0 FAIL | ✔ |
| Leakage matrix | "108 features assessed, 1 dropped" | 108 rows, 107 KEEP / 1 DROP — **engineered features only** | ✔ but see V-4 |
| API routes | README "14", before_after "9", showcase "15" | **15** | ✘ D-1 |
| Dashboard screens | README/status "14", before_after "9", showcase "5" | **5** | ✘ D-1 |
| Reason-template coverage | 31.4 % | 72 / 229 | ✔ |
| SHAP-weighted coverage | 75.4 % (target 90 %) | computed over the **top 30 features only** | ✘ X-1 |

---

## 4. What is genuinely strong

These should be protected during hardening: none of the roadmap items below should weaken them.

1. **Reproducible baseline discipline.** The V0 baseline is reproduced to 16 decimal places before any comparison; the reproduction is a hard-tolerance regression test.
2. **Feature-engineering architecture.** One `FeatureSpec` generates the SQL, the documentation and the availability matrix, so code and documentation cannot drift. 31 closed-form formula tests with hand-computed expectations caught a real `greatest()` NULL bug (ADR-017).
3. **Leakage control on engineered features is measured, not asserted.** I independently confirmed from the bronze Parquet that every `DAYS_*`/`MONTHS_BALANCE` column used by instalments, POS, credit-card and previous-application features is ≤ −1, and that the only time-ambiguous columns (`DAYS_LAST_DUE_1ST_VERSION`: 224,392 positive non-sentinel rows) are not used. The one real violation (`DAYS_CREDIT_UPDATE`) was found and dropped.
4. **Preprocessing is fitted inside the pipeline on the training split only** — the specific V0 defect is gone — and a train/serve dtype guard exists because a test caught the skew.
5. **Calibration protocol is exemplary.** Methods compared out-of-fold, in-sample numbers published next to them to show why they would mislead, the admissibility rule fixed in advance, and the honest answer ("no calibrator needed") reported. I could find no flaw in it (§11).
6. **Model and policy are separate versioned objects**; every prediction in the audit trail links to both; overrides require a reason, validated at three layers.
7. **Honest scoping.** The project says, in the README, model card, validation matrix and ADRs, that the label is not a Basel default, that there is no LGD/EAD/EL, no out-of-time validation (ADR-005, declared unavailable rather than simulated), that economics are invented, that monitoring is simulated, and that fairness will never be certified (`check_fairness` cannot return PASS by construction).
8. **Null results are reported as null results** (tuning, calibration), and the pre-policy benchmark was preserved (`benchmark_pre_policy.*`) rather than overwritten.
9. **Engineering hygiene:** lockfile-pinned container, non-root image, health checks that can fail (503 on not-ready), Postgres + SQLite paths, Alembic baseline, CI that builds and smoke-tests three images.

---

## 5. Confirmed methodological weaknesses (index)

Each is detailed in the section named in the last column.

| ID | Severity | Weakness | Section |
| --- | --- | --- | --- |
| MS-1 | HIGH | Champion never selected on the deployable feature set | §8 |
| MS-2 | HIGH | Tuning artefact ≠ evaluated configuration; tie rule inconsistent with ADR-019 | §8 |
| MS-3 | MEDIUM | 0.0794 overfitting gap accepted without a decision rule | §8 |
| MS-4 | MEDIUM | CV selection script exists but was never run; covers 2 families | §8 |
| MS-5 | LOW | Final model fitted on 70 % of the data; no refit decision recorded | §8 |
| V-1 | HIGH | Test split is a contaminated reporting holdout; documents disagree about it | §9 |
| V-2 | MEDIUM | No confidence intervals on the headline holdout metrics | §9 |
| V-3 | MEDIUM | Generalisation estimated from one random split only | §9 |
| V-4 | MEDIUM | ~117 raw application inputs have no availability/leakage assessment | §9 |
| T-1 | HIGH | Served 3-action policy is never costed; "36.3 %" belongs to a binary rule | §10 |
| T-2 | MEDIUM | Threshold precision overstated (bootstrap interval 0.076–0.102) | §10 |
| T-3 | LOW | Decline multiplier 2.0 is arbitrary and unexamined | §10 |
| E-1 | HIGH | No EXT_SOURCE ablation; indicative loss −0.024 AUC | §12 |
| E-2 | MEDIUM | Only the top 30 SHAP rows are stored; EXT dependence cannot be totalled | §12 |
| F-1 | HIGH | Feature policy removes columns, not information (age R² 0.966) | §13 |
| F-2 | MEDIUM | No before/after feature-policy fairness comparison | §13 |
| F-3 | MEDIUM | Subgroup metrics lack uncertainty and calibration-by-group | §13 |
| M-1 | MEDIUM | Drift perturbations are internally inconsistent; stated expectations unmet | §16 |

## 6. Confirmed engineering weaknesses

### EN-1 — The full-data CI lane and CONTRIBUTING reference scripts that do not exist · **HIGH**
- **Evidence:** `.github/workflows/ci.yml:93-94` runs `scripts/run_pipeline.py` and `scripts/validate_release.py`; `CONTRIBUTING.md:24` repeats the first. Neither file exists in `scripts/` (26 files, listed by `git ls-files`). `make pipeline` is the only end-to-end route, and its `train` target runs `train_models.py` with **no `--only`**, i.e. trains the full 7-model field, re-runs `select_champion`, and may pick a different champion than the committed one (XGBoost is statistically tied — §8). It also omits `ablation.py` and `model_selection.py`.
- **Affected files:** `.github/workflows/ci.yml`, `CONTRIBUTING.md`, `Makefile`, `scripts/train_models.py`.
- **Proposed solution:** write one `scripts/run_pipeline.py` that executes the stages in order with explicit stage manifests and a `--from/--to` switch; write `scripts/validate_release.py` as the *recompute-and-compare* check described in G-1; make training stage take the champion from the pre-registered selection output rather than re-selecting implicitly.
- **Effort:** M. **Dependencies:** MS-1/MS-4 (defines what "train" does); G-1.
- **Acceptance:** `uv run python scripts/run_pipeline.py` on a machine with the Kaggle zip completes and exits 0; `validate_release.py` exits non-zero if any headline metric moves by > 1e-6 from the frozen record; the workflow's manual lane runs green once.

### EN-2 — The served champion was pickled under a different scikit-learn than the one locked · **MEDIUM**
- **Evidence:** loading `lightgbm.joblib` / `lightgbm_calibrated.joblib` under the locked environment raises `InconsistentVersionWarning: Pipeline … from version 1.8.0 when using version 1.9.1` (also `OrdinalEncoder`). `uv.lock` pins 1.9.1, and `DECISIONS`/status claim the container "is identical to the tested environment". The tuned model and scorecard (Oct 5) load without the warning. No manifest records library versions.
- **Affected files:** `artifacts/models/lightgbm_calibrated.joblib`, `uv.lock`, `scripts/train_models.py`.
- **Solution:** retrain the champion inside the locked environment (this happens naturally in the MS-1 re-run); record `sklearn`, `lightgbm`, `pandas`, `numpy` versions and the `uv.lock` hash in every model manifest; fail `load_runtime` on a mismatch.
- **Effort:** S. **Dependencies:** MS-1. **Acceptance:** no `InconsistentVersionWarning` when loading any committed artefact; manifest carries library versions; a unit test asserts the check fires on a mismatch.

### EN-3 — The slow lane never runs in CI, and coverage excludes the stage scripts · **MEDIUM**
- **Evidence:** CI runs `-m "not slow"`. The 20 slow tests (baseline regression, bronze/silver/gold integration) passed locally in 26 s but run nowhere automatically. Coverage `source` is `credit_risk, api, database`; `scripts/` (every evidence generator) and `app/` are unmeasured. Fast-lane coverage of `features/gold.py` is 44 %, `features/silver.py` 51 %, `pipelines/splits.py` 71 %.
- **Solution:** add a scheduled/manual job that runs the slow lane against a small committed fixture or the cached Parquet; add a smoke test that imports and `--help`s every script; add targeted tests for `gold.py`/`silver.py`/`splits.py` on fixture tables; include `scripts` in coverage `source`.
- **Effort:** M. **Dependencies:** none. **Acceptance:** slow lane has a CI job (even if manual); every script is import-tested; coverage of the three modules ≥ 80 %.

### EN-8 — `subsample` is inert in the champion, and in the tuned artefact · **MEDIUM**
- **Evidence:** LightGBM ignores `subsample` unless `subsample_freq > 0`. `candidates.py` sets `subsample=0.8` without `subsample_freq` (verified `subsample_freq=0` on the loaded estimator). The tuned artefact has `subsample=0.85, subsample_freq=0` (see MS-2). The documented hyper-parameters therefore overstate what the model does, and the Optuna space spends a dimension on a parameter that has no effect on the final fit.
- **Solution:** set `subsample_freq=1` explicitly (or remove `subsample`) and record the decision; include it in the MS-1 re-run.
- **Effort:** S. **Dependencies:** MS-1/MS-2. **Acceptance:** loaded estimator parameters equal the documented ones; a test asserts no declared hyper-parameter is inert.

### EN-5 — API has no in-app authentication; policy JSON is not valid JSON · **LOW**
- **Evidence:** no `Depends`/key/CORS in `api/main.py`; `/audit`, `/registry`, `/analyst` are open (production compose puts Caddy basic-auth in front; dev compose does not). `artifacts/policy/policy-v1.json` contains the literal `Infinity`, which Python accepts and strict parsers reject (it already broke Postgres once).
- **Solution:** document the trust boundary in `DEPLOY.md` and the API docstring; encode the top band as `null` with a documented meaning.
- **Effort:** S. **Acceptance:** `jq . policy-v1.json` succeeds; DEPLOY states what is and is not protected.

### EN-6 — Reproduction from a clone is not possible without Kaggle credentials and ~25 min · **LOW**
- **Evidence:** `data/gold/`, `splits.parquet`, and nine of ten model artefacts are git-ignored; only the served artefact is committed. This is a reasonable choice (data licensing), but it means the evidence files cannot be re-derived from the clone alone, and the CI full-data lane (EN-1) is the only guard.
- **Solution:** record the Kaggle zip SHA-256 and the expected gold-table digest in the repo; `validate_release.py` verifies them. **Effort:** S.

### EN-7 — Orphan and stale material · **LOW**
`scripts/model_selection.py` has never produced output (MS-4); `reports/evidence/`, `reports/results/`, `reports/figures*/`, `reports/tables/`, `reports/report_sources/` are V0-era evidence mixed into the V2 `reports/` tree; `make lint` omits `api`/`database` which CI lints. **Effort:** S. **Acceptance:** V0-era material under `reports/legacy/` (or referenced from `LEGACY_V0.md`); `make lint` matches CI.

---

## 7. Documentation / code inconsistencies

| ID | Sev | Inconsistency | Evidence | Fix |
| --- | --- | --- | --- | --- |
| D-1 | MEDIUM | `before_after.md` hard-codes detail strings and only checks that the evidence *file exists*, so "28 of 28 claims evidenced" is weaker than it reads. Concretely: "Champion/challenger benchmark — 7 models, paired bootstrap" (current `benchmark.json` has **1** model, no paired comparisons); "FastAPI — 9 endpoints" and "Dashboard — 9 screens" (actual: **15 routes, 5 sections**; README says 14 and 14; IMPLEMENTATION_STATUS says 14 and 14; showcase says 15 and 5) | `scripts/before_after.py:84,129,134`; `api/main.py` (15 `@app` routes); `app/dashboard.py:630` | derive counts from the code (route list, `SCREENS`), derive detail strings from the JSON, and make the check content-aware |
| D-2 | HIGH→see V-1 | "The test split is scored once, after model selection is frozen" (`splits.md`); "scored once … played no part" (`calibration_report.md`); README/model card/showcase call the numbers "Test" without the caveat | `scripts/build_splits.py:139`, `scripts/calibrate_model.py:245` | V-1 |
| D-3 | LOW | `DECISIONS.md` "Pending decisions" table lists four decisions that were all taken; `KNOWN_LIMITATIONS.md` header says "Last updated 2026-08-19" but contains 2026-10-05 content; its §6 bullet 1 says "No tuning was run to close it" while the same section reports the tuning run; ADR-016 says "88 features declared → 87 kept" while README/cards say "108 assessed" (the 88 are silver-only; the 20 application features are the difference — undisclosed) and the resolved table has two near-duplicate rows | files named | regenerate or hand-correct; add a doc-consistency test that greps for the stale strings |
| D-4 | LOW | `reports/final/model_comparison.csv` scorecard test AUC 0.748558 vs scorecard report/artefact 0.748590 — the comparison was generated ~45 s before the scorecard was regenerated | `before_after.md` 07:53:09 vs `scorecard_report.md` 07:53:54 | generation order enforced by the pipeline (EN-1); scorecard fit determinism check |
| D-5 | MEDIUM | Explainability report and model card say protected attributes are suppressed from reason phrases "even when the model uses them" and list `AGE_YEARS, CODE_GENDER, DAYS_BIRTH, NAME_FAMILY_STATUS` — none of which the model has used since ADR-029. The reason templates for them are dead code | `reports/explainability/report.md` §1; `MODEL_CARD.md` | regenerate with accurate text; drop dead templates or keep as a guard with a comment |
| D-6 | LOW | `tuning_report.md` header reads **"Verdict: ACCEPTED"** while §4 says "No" (gain did not transfer) and the champion is unchanged; IMPLEMENTATION_STATUS marks the study VERIFIED | `tuning/search.py:verdict_for`, report | split the verdict into "search accepted by CV rule" and "champion decision" |
| D-7 | MEDIUM | Showcase/career text: "champion/challenger comparison with **paired-bootstrap selection**" (true only of the pre-policy 7-model field); "sex/age/family status **excluded from the model**" (F-1); "independent validation layer" (G-1) | `showcase/README.md`, `reports/final/CAREER_PACKAGING.md` | wording corrections after the P0 work, so they describe the final protocol |
| D-8 | LOW | Registry report lists artefact `lightgbm.joblib`, runtime manifest serves `lightgbm_calibrated.joblib` | `registry_report.md`, `runtime_manifest.json` | G-3 |

---

## 8. Model-selection issues

### MS-1 — Champion never selected on the deployable feature set · **HIGH** (confirms concern A)
- **Evidence:** `reports/models/benchmark_pre_policy.json` holds seven models, **all with 233 inputs** (`layout.n_total`), generated 2026-08-19. `reports/models/benchmark.json` (2026-10-04) holds **one** model, LightGBM with 229 inputs, produced by `train_models.py --only lightgbm`; its `selection.rule` reads "single explicitly requested restricted candidate", i.e. no selection took place. XGBoost was statistically tied with LightGBM pre-policy (paired ΔAUC +0.0012, CI [−0.0008, +0.0032]); the champion was then broken on calibration bias, latency, size. IMPLEMENTATION_STATUS does disclose this, but the README, `before_after.md`, validation matrix and showcase describe the champion/challenger as current.
- **Indicative check (Appendix B, validation split only, not committed):** on the 229-input set — LightGBM 0.78248; XGBoost 0.78145 (paired ΔAUC +0.0010, CI [−0.0013, +0.0029], still tied; train–val gap **0.107**); CatBoost 0.77794 (Δ +0.0045, CI [+0.0021, +0.0068], worse; gap 0.018); logistic regression 0.77036 (Δ +0.0121, worse). So the *family* ranking very probably survives. What is missing is the evidence, not (probably) a different champion — and the right tie-break (gap, calibration) has not been applied to the final set.
- **Affected files:** `scripts/train_models.py`, `reports/models/*`, `README.md`, `reports/final/before_after.md`, `validation_reports/*`.
- **Proposed solution:** one pre-registered selection run on the policy feature set — LightGBM (baseline and regularised), XGBoost, CatBoost, logistic regression (and the scorecard as the intrinsic-interpretability reference) — under repeated stratified CV on train+validation (e.g. 5×3, which `scripts/model_selection.py` already implements for two families), paired differences with CIs, selection rule written to disk *before* the run and including the overfitting gap and calibration as tie-breakers. Do **not** add further families.
- **Effort:** M–L (compute dominated: ~7 × 15 fits). **Dependencies:** MS-2 and EN-8 first; F-1 decision on the feature set *before* running, so the selection happens once on the final features.
- **Acceptance:** `reports/model_selection/` exists with per-fold results and paired CIs; the champion named in `runtime_manifest.json` equals `selection.champion`; every document that mentions the benchmark cites the post-policy run; the pre-policy benchmark remains, labelled "superseded".

### MS-2 — "Tuned" artefact is not the tuned configuration; tie rule contradicts ADR-019 · **HIGH** (confirms concern B)
- **Evidence (artefacts):** baseline = `lightgbm.joblib` (400 trees, depth 6, 31 leaves, `reg_alpha=0`, train 0.8619 / val 0.7825 / **gap 0.0794**). Tuned = `lightgbm_tuned.joblib` (550 trees, depth 7, 15 leaves, `min_child_samples=40`, `reg_alpha=3.51`, `lr=0.0257`; train 0.8084 / val 0.7809 / **gap 0.0275**; test 0.7800 — the repository never reports the tuned test score, I scored it only to characterise it).
- **Evidence (defect):** `tuning/search.py:67` fixes `subsample_freq=1` for every trial, so bagging at the sampled `subsample` was **on** in all 25 CV evaluations. `scripts/tune_model.py` then refits `entry.build(seed).set_params(**result.best_params)`; `study.best_params` contains only the *suggested* parameters, so `subsample_freq` reverts to 0. The artefact scored on validation has no bagging — it is not what the study evaluated. The untuned CV baseline (`params={}`) also has no bagging, so the "+0.0094 CV improvement" compares a bagged configuration with an un-bagged baseline.
- **Evidence (comparison method):** the tuning report decides "not swapped … a tie" using a fixed 0.002 noise floor. The project's own rule (ADR-019) is the **paired bootstrap**. Run on validation (1,000 resamples, Appendix B): baseline − tuned = **+0.00162, CI [+0.00014, +0.00318]**, i.e. under ADR-019 they are *not* tied; the baseline is marginally better on validation and the tuned model marginally better on test Brier. No statistical comparison of gap, calibration, or log-loss exists. The study also ran on a 60,000-row subsample (28 % of train) with 3-fold CV and 25 trials of a 9-dimensional space, which the report itself calls light.
- **Affected files:** `src/credit_risk/tuning/search.py`, `scripts/tune_model.py`, `reports/tuning/*`, `artifacts/models/lightgbm_tuned.joblib`.
- **Proposed solution:** (1) carry `fixed` into the refit (merge `{**space.fixed, **best_params}`); (2) make the CV baseline use the same fixed params; (3) report the tuned model with paired CIs on AUC, log-loss, Brier and gap, using the same rule that selects champions; (4) fold the tuned model into the MS-1 selection as an ordinary candidate rather than a side study; (5) re-run on the full training split (or ≥ 50 %) with more trials if compute allows, otherwise state the limitation.
- **Effort:** M. **Dependencies:** none (do first). **Acceptance:** a unit test asserts `refit_params ⊇ study.fixed`; the tuning report states the paired ΔAUC with CI between the *exact* artefact and the baseline; verdict wording distinguishes "search improved CV" from "champion changed".

### MS-3 — Overfitting gap accepted without a rule · **MEDIUM**
- **Evidence:** train–validation AUC gap 0.0794; the validator flags REVIEW at gap > 0.05 (`check_discrimination`), then IMPLEMENTATION_STATUS/README treat the REVIEW as a permanent property. A model with gap 0.0275 exists and is within ~0.0016 AUC. The selection rule in `train_models.py` has no gap term. This is a *decision* the project never made explicitly: either gap matters (then the rule must include it) or it doesn't (then the validator should not flag it).
- **Solution:** include the gap (and log-loss/ECE) in the pre-registered tie-break (MS-1); if the regularised model is selected the Discrimination dimension should read PASS for the right reason. **Effort:** S (rule only). **Dependencies:** MS-1. **Acceptance:** rule text names the gap; validator and selection use the same threshold, taken from one config value.

### MS-4 — The CV selection protocol exists but was never executed · **MEDIUM**
- **Evidence:** `scripts/model_selection.py` (commit `bd96c22`) implements 5-fold × 3-seed CV on train+validation with an eligibility rule — and its docstring says "the serving champion is chosen among restricted candidates using 5 folds across 3 fixed seeds". `reports/model_selection/` **does not exist**; the script appears only in CONTRIBUTING. It covers only `restricted_lightgbm`, `restricted_tuned_lightgbm`, `restricted_logistic` (and an unrestricted reference). It would also fit its "final" model on train+validation and score the holdout, which is a different artefact from the served one. The docstring therefore describes a protocol that did not produce the served champion.
- **Solution:** finish it as the single selection script (MS-1): add XGBoost and CatBoost, emit paired CIs, write the rule first, write the champion pointer that training consumes. **Effort:** M. **Acceptance:** output directory committed; docstring true.

### MS-5 — Champion fitted on 70 % of the labelled data · **LOW**
The served model is trained on train only; validation (15 %) is used only for calibration and threshold. That is defensible (it keeps the thresholds honest), but the decision is not recorded. **Solution:** an ADR stating "train-only for serving; refit on train+validation is deliberately not done because the threshold and calibrator were fitted on validation scores", or do the refit after policy freeze and re-check calibration. **Effort:** S.

---

## 9. Validation issues

### V-1 — The test split is a contaminated reporting holdout; the documents do not agree · **HIGH** (confirms concern C)
- **Evidence of exposure:** the test split is scored and published by: `train_models.py` (every candidate, every run), `calibrate_model.py` (all three calibrators side by side), `threshold_lab.py` (§5 "held-out confirmation"), `train_scorecard.py`, `explain_and_fairness.py` (SHAP on 5,000 test rows; all subgroup metrics), `monitoring.py` (test as "current"), `ablation.py`. Development decisions (the feature-policy retrain, ADR-029) were discussed with the test delta (0.7854 → 0.7807) in view. I scored it too, to re-verify metrics (disclosed in Appendix A). **No selection rule reads it** — champion, calibrator and threshold are chosen on validation — which is why the numerical damage is small (validation and test AUC differ by 0.0018). But it is not a lockbox.
- **Disclosed correctly in:** `CONTRIBUTING.md`, `reports/ablation/ablation.md`, `api/service.py` (`/model` → "reporting holdout previously exposed"), `scripts/model_selection.py`.
- **Wrong or missing in:** `reports/validation/splits.md` §4 ("The test split is scored once, after model selection is frozen"), `reports/calibration/calibration_report.md` §2 ("scored once … played no part"), `benchmark.md` ("the test split played no part"), `threshold_report.md` §5 ("applied … once"), `PROJECT_MASTER_PLAN.md` ("test set untouched during selection"), `src/credit_risk/pipelines/splits.py` docstring. README headline table, model card "Performance", showcase and career packaging label the figures "Test" with no caveat.
- **Proposed solution:** one named concept — **"reporting holdout (previously exposed)"** — used in every generated document and column header; one sentence in the README table footnote; remove "once" language or qualify it ("for the *decision*, the holdout played no part; it was scored many times for reporting"). Do **not** claim a lockbox. If a genuinely fresh estimate is desired, the only honest option here is a new random re-split of train+validation for a nested estimate (V-3), which is also not a lockbox.
- **Effort:** S–M (generator text + regeneration). **Dependencies:** none; regenerate after MS-1. **Acceptance:** `grep -ri "scored once\|played no part\|untouched"` over generated docs returns only lines that qualify the statement; README and model card use "reporting holdout".

### V-2 — Headline metrics carry no uncertainty · **MEDIUM**
- **Evidence:** `bootstrap_auc_ci` and `paired_auc_difference_ci` exist and are used for *validation* AUC in the benchmark; the README, model card, showcase and CV bullets quote test AUC 0.780722 to six places with no interval. At 46,126 rows with 3,723 events the 95 % interval is roughly ±0.008 (the benchmark's own validation interval is [0.7747, 0.7900]). Quoting 0.7807 vs V0 0.7711 as "+0.0096" without the paired interval overstates precision.
- **Solution:** report AUC, PR-AUC, Brier, KS, ECE with bootstrap CIs on the holdout; report the V0-vs-V2 difference with a paired CI. **Effort:** S. **Dependencies:** MS-1 (final model). **Acceptance:** model card and README show intervals; paired V0-vs-V2 CI computed.

### V-3 — Generalisation is estimated from one random split · **MEDIUM**
- **Evidence:** all headline numbers come from a single 70/15/15 split. There is no repeated or nested estimate, so split-to-split variance of AUC, gap, calibration and threshold is unknown. (Out-of-time validation is correctly declared unavailable — keep that.)
- **Solution:** the MS-1 repeated CV supplies this; report fold mean ± SD for AUC, log-loss, ECE and gap. **Effort:** included in MS-1.

### V-4 — Raw application columns are outside the availability / leakage matrix · **MEDIUM**
- **Evidence:** the matrix has 108 rows: 88 silver features + 20 engineered application features. The model consumes **about 117 further raw application inputs** (the ablation's `application_only` set; everything in the gold table other than the 108 matrix rows, the 6 history flags, the identifiers and the policy exclusions): `FLAG_DOCUMENT_2…21`, `DAYS_LAST_PHONE_CHANGE`, `AMT_REQ_CREDIT_BUREAU_*`, `HOUR_APPR_PROCESS_START`, `OBS/DEF_*_CNT_SOCIAL_CIRCLE`, the `*_AVG/_MODE/_MEDI` housing block, etc. Several of these have an application-time ambiguity that the public data dictionary does not resolve (documents and phone changes can be post-application events). The README row "Leakage analysis — 108 features assessed" and the validator's "Leakage control PASS" read as covering the model; they cover roughly half of its 229 inputs.
- **Solution:** extend the declarative matrix to *every* model input with an availability judgement from the data dictionary, mark the ambiguous groups (documents, phone change, bureau-enquiry counts) and run a group ablation on them. **Effort:** M. **Dependencies:** none. **Acceptance:** matrix covers 100 % of model inputs (a test enforces `set(model inputs) ⊆ set(matrix)`); ablation of each ambiguous group reported.

---

## 10. Threshold / policy issues

### Trace of 0.0970 (concern D)

| Step | Split / object | Evidence |
| --- | --- | --- |
| Probabilities | validation scores from `CalibratedModel.predict_risk` (identity calibrator, fitted on validation) | `scripts/threshold_lab.py:79-86` |
| Optimisation | sweep of 1,001 thresholds on **validation**, minimise `10·FN + 1·FP` | `threshold_lab.py:88-93` |
| Frozen evaluation | the same threshold applied once to **test** (recall 0.6417, cost 0.4930) | `threshold_lab.py:128-130`, report §5 |
| Headline "36.3 %" | validation default-vs-optimal, `best["cost_saving_share"]` | `threshold_report.md` §1 |

**The suspected defect — the reporting holdout used both to optimise and to evaluate the threshold — is not present.** The design is the conceptually correct one (fit on train, choose on validation, evaluate frozen on the holdout). The real problems are different:

### T-1 — The served policy is three-action, the cost optimisation is two-action · **HIGH**
- **Evidence:** the cost matrix assigns cost to *flag* (reject) vs *not flag*. At 0.0970 the flag rate is 25.2 % (validation). But `policy-v1` accepts below 0.097, sends 0.097–0.194 to MANUAL_REVIEW (16.0 % of test) and **declines only ≥ 0.194 (9.6 %)**. Nothing models the cost, accuracy or capacity of the review step, so the expected cost of the policy actually served is never computed. "Moves from 0.50 to 0.0970 reduces expected cost by 36.3 %" and the CV/showcase "−36 % simulated cost" describe a binary reject-at-0.097 rule that the platform does not run.
- **Affected files:** `scripts/threshold_lab.py`, `decisioning/policy.py`, `configs/policy.yaml`, README, showcase, career packaging, model card.
- **Proposed solution:** add `review_cost` and a simulated `review_accuracy` (or a review capacity) to `policy.yaml`, evaluate the expected cost of the *three-band* policy by band on validation, choose both thresholds (grid over review × decline) on validation, and report the frozen policy on the holdout once. If that is judged over-engineering, relabel the 36.3 % as "binary reject rule" everywhere and say plainly that the 3-band policy is not cost-evaluated.
- **Effort:** M. **Dependencies:** MS-1 (final model scores). **Acceptance:** `threshold_lab.json` contains the expected cost of the served policy; no document attributes the binary-rule saving to the three-band policy.

### T-2 — Threshold precision is overstated · **MEDIUM**
- **Evidence:** bootstrapping the optimum on validation (300 resamples, Appendix B) gives a median 0.086 and a 95 % interval **[0.076, 0.102]**; every threshold in 0.074–0.108 is within 1 % of the minimum cost. The same procedure moved the optimum from 0.083 (233 inputs) to 0.097 (229) when four columns were removed — consistent with an instability, not a precise optimum. The report prints "0.0970" and the policy bands 0.0485/0.097/0.194 are derived from it.
- **Solution:** report the optimum with a bootstrap interval, and choose the operating point as the centre of the near-flat region (or on OOF scores from the MS-1 CV, which uses 3× more rows). Keep the sensitivity table to FN:FP ratios (it is good). **Effort:** S. **Dependencies:** MS-1. **Acceptance:** threshold reported with interval; policy version bumped (`policy-v2`) if the value changes.

### T-3 — Decline multiplier · **LOW**
`decline_multiplier: 2.0` is a free constant with no justification, sensitivity or cost basis. **Solution:** fold into T-1's two-threshold search or state it is arbitrary. **Effort:** S.

### T-4 — Residual "default" wording in cost text · **LOW**
`threshold_report.md`, `MODEL_CARD.md`, `threshold.py` docstring and `threshold_lab.py:257,278` say "more likely than not to default" and "a missed default". The label is payment difficulty. **Solution:** "missed payment-difficulty event". **Effort:** S.

---

## 11. Calibration issues (concern E)

**Traced and found sound.** Identity, sigmoid (Platt on log-odds) and isotonic are all fitted on validation; selection reads **5-fold cross-fitted** scores only (`cross_fitted_scores`, seeded), admissibility = costs < 0.002 AUC vs uncalibrated, then lowest log-loss, then Brier. Out-of-fold validation: identity log-loss 0.238580, Platt 0.238627, isotonic 0.240397 → identity wins. The test split is scored afterwards and played no part in the choice; isotonic's in-sample ECE of exactly 0.000000 against its worst test log-loss (0.2427) is published as the cautionary tale. The final artefact is `CalibratedModel(pipeline, IdentityCalibrator)`, i.e. the raw score. I recomputed the identity values and they match.

The claim "no calibration is needed" is **supported** for mean level and for ECE (0.0040 test, 0.0047 validation) and by the Platt fit being near identity (slope 1.008, intercept 0.037). What is thin:

### C-1 — Calibration evidence is calibration-in-the-large plus binned ECE only · **LOW**
- **Evidence:** no calibration slope/intercept CI on the holdout, no reliability CI bands, no calibration *by subgroup* (the fairness table has a per-group mean bias but no curve), selection used one 5-fold seed. The headline "bias −0.0003" is the test value; validation bias is −0.0013 — both inside noise at 3,700 events, so "approximately zero" is fair, but the intervals are not shown.
- **Solution:** add bootstrap CIs to ECE/bias/slope, group-wise reliability for the fairness attributes, and repeat the OOF selection over several seeds (one line of config). Do **not** add a calibrator.
- **Effort:** S. **Dependencies:** MS-1 (final model). **Acceptance:** calibration report shows intervals and group reliability; selection result is stable across ≥ 5 seeds.

### C-2 — The artefact is named "calibrated" but is an identity wrapper · **LOW**
Not wrong (documented as `identity`), but `lightgbm_calibrated.joblib` invites the reading that a calibrator was fitted; the registry registers the inner pipeline's hash, the model card the wrapper's (G-3). **Solution:** name it for what it is (`champion.joblib` + `calibration: identity` in the manifest). **Effort:** S.

---

## 12. EXT_SOURCE issues (concern F)

### E-1 — No EXT_SOURCE ablation exists; dependence is large · **HIGH**
- **Evidence (what exists):** `reports/ablation/ablation.md` ablates only *relational* features (application-only 117 → +derived 136 → full 229). Nothing removes EXT_SOURCE. **Dependence:** seven model inputs depend on the three raw scores — `EXT_SOURCE_1/2/3` plus derived `EXT_SOURCE_MEAN/MIN/MAX/COUNT` (`features/application.py:157-199`). In the stored top-30 SHAP table five of them appear (`EXT_SOURCE_2` individually does not) and together hold **31.7 %** of the top-30 mean|SHAP| mass; `EXT_SOURCE_MEAN` alone is the #1 feature with 20.7 % — four times the next feature. The scorecard also uses three of its 15 (`EXT_SOURCE_MEAN` IV 0.607, `_3` 0.327, `_1` 0.154) and the worked example's largest contribution is EXT. Reason codes lead with EXT in all three published examples.
- **Indicative ablation (Appendix B, validation only):** removing all seven → **0.7583** vs 0.7825, **ΔAUC = −0.0242**. For scale, the project's headline "+0.026 from relational data" and the whole V0→V2 gain (+0.0096) are the same order. Removing `EMPLOYED_LIFE_RATIO` alone costs −0.0010.
- **Provenance:** opaque. The Kaggle description says "normalized score from external data source"; nothing else is known, and the project says so (KNOWN_LIMITATIONS §2) — this is correctly disclosed. What is not disclosed is the *magnitude* of dependence.
- **Affected files:** `scripts/ablation.py`, `reports/ablation/*`, README, showcase, model card.
- **Proposed solution:** extend `ablation.py` with `no_ext_source` (and `ext_only`) arms using the MS-1 repeated CV so the effect has a CI; report the performance, calibration and subgroup behaviour of the no-EXT model as an *alternative operating mode*; add one sentence to README/showcase: "about 2.4 AUC points depend on three opaque external scores". Do not swap champions on this evidence alone — the point is transparency.
- **Effort:** S–M. **Dependencies:** MS-1 (same CV harness). **Acceptance:** ablation table with CIs; model card "Performance" has a no-EXT row; EXT dependence stated in the portfolio documents.

### E-2 — SHAP importance is stored for the top 30 only · **MEDIUM**
`global_importance(top_n=30)` is the only persisted importance, so the full 229-feature share of EXT (and of any group) cannot be computed from the repository, and `template_coverage` is computed on the same truncated table (X-1). **Solution:** persist the full mean|SHAP| vector (229 rows) and a group-level roll-up (EXT / income-affordability / bureau / instalments / …). **Effort:** S. **Acceptance:** `global_importance_full.csv`; group shares in the report.

---

## 13. Fairness issues (concern G)

**What is measured today** (`fairness/subgroups.py`, `reports/fairness/*`): for six attributes — gender, age band, education, family status, income band, region rating — on the test split: group size and share, observed event rate, mean predicted risk, flag rate with a 95 % CI, flag-rate ratio, **ROC-AUC, Brier, calibration bias, TPR, FPR, precision**, a reliability flag for groups < 500 rows, and a disparity summary (flag-rate gap, four-fifths ratio, TPR/FPR/AUC/event-rate gaps). So the premise "only flag-rate / four-fifths" is **not accurate**; the project measures much of what the brief lists. 5 of 6 attributes trip the four-fifths screen (age 0.24, region 0.33, education 0.45, family status 0.53, gender 0.73). The verdict can never be PASS. No fairness claim is made. What is missing:

### F-1 — The policy removes columns, not information · **HIGH**
- **Evidence:** `EMPLOYED_LIFE_RATIO = DAYS_EMPLOYED / DAYS_BIRTH` (`application.py:64`) is in the 229 inputs together with `EMPLOYED_YEARS`; their ratio reconstructs age exactly (correlation 1.0000 on the 252,135 applicants with employment). More generally, a LightGBM regressor trained on the 229 serving inputs predicts `AGE_YEARS` on validation with **R² = 0.966**, and a classifier predicts `CODE_GENDER` with **AUC = 0.902**. `CNT_CHILDREN`, `CNT_FAM_MEMBERS`, `CHILDREN_RATIO`, `INCOME_PER_PERSON`, `CREDIT_PER_PERSON` remain as family-status proxies and are *not* in `proxy_risk_monitored` (which lists only education, income, regional density). ADR-029 and KNOWN_LIMITATIONS word this correctly ("reduction in direct reliance, not a fairness control"); the README, showcase and career bullets say "sex, age and family status **excluded from the model**".
- **Affected files:** `src/credit_risk/features/application.py`, `configs/feature_policy.yaml`, `README.md`, `showcase/README.md`, `reports/final/CAREER_PACKAGING.md`.
- **Proposed solution:** (a) add to the policy an explicit rule that no *derived* feature may be a function of an excluded column, enforce it with a test (parse `FeatureSpec.expr`), and remove `EMPLOYED_LIFE_RATIO` (cost ≈ −0.001 AUC); (b) add a **proxy-recoverability report** (age R², gender AUC, family-status AUC from the serving inputs) as a first-class artefact, so the claim becomes "direct attributes and direct derivatives excluded; recoverability from remaining inputs is X"; (c) extend `proxy_risk_monitored` to the household-size family; (d) reword the portfolio claims.
- **Effort:** S–M. **Dependencies:** must land **before** the MS-1 selection run (changes the feature set). **Acceptance:** test fails if any derived feature references an excluded column; recoverability numbers in the fairness report; no document says "excluded from the model" without the proxy caveat.

### F-2 — No before/after feature-policy comparison · **MEDIUM**
ADR-029 reports only "5 of 6 still flagged (age ratio 0.24)". The pre-policy subgroup table was never regenerated in the current format, so the actual effect of the policy on flag rates, TPR/FPR and AUC gaps is unknown. **Solution:** run the same subgroup analysis for the pre-policy (233-input) LightGBM — the artefact family still exists from `benchmark_pre_policy` and can be re-fitted — and publish a paired table. **Effort:** S–M. **Acceptance:** `fairness_before_after.csv` with per-attribute gap deltas.

### F-3 — Subgroup uncertainty and calibration · **MEDIUM**
Only the flag rate has a CI. AUC, TPR, FPR, precision, Brier and calibration bias per group are point estimates (group n from 573 to 32,761). No group-wise reliability curve (links to C-1); no intersectional cut (age × gender); the evaluation is on the reporting holdout only. **Solution:** bootstrap CIs on all subgroup metrics, group reliability plots, one intersectional table, repeated on OOF scores from the MS-1 CV for 3× more rows. **Effort:** M. **Acceptance:** every subgroup number has an interval; the disparity table reports whether each gap's CI excludes zero.

### F-4 — Minor · **LOW**
Group "XNA" (n=1) and "Academic degree" (n=17) are correctly flagged unreliable; keep. The four-fifths screen is an employment-law heuristic applied to flag rate — the report says so; keep that caveat when adding intervals.

---

## 14. Explainability issues (concern H)

**Verified:** global SHAP (TreeExplainer on the transformed space, 5,000 test rows); local SHAP; **deterministic** reason codes (same input twice → identical codes, asserted); counterfactual explorer restricted to four actionable features (`AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, `AMT_INCOME_TOTAL`) with bounded ranges and recomputation of dependent derived features, outputs labelled non-causal; SHAP additivity check against the raw score.

### X-1 — "SHAP-weighted coverage" exists but is computed on a truncated table · **MEDIUM**
- **Evidence:** the report states template coverage **31.4 %** (72/229) and importance-weighted coverage **75.4 %**, target 90 % **not met**. The 75.4 % is `covered_importance / total_importance` over the *top-30* importance rows (`explain_and_fairness.py:134-137` passes `top_n=30` data), so the denominator excludes 199 features. The true full-model figure is unknown. Local explanations fall back to "`FEATURE` raises the score" for uncovered features (visible in the three worked examples — `PREV_CNT_PAYMENT_MEAN`, `BUREAU_DAYS_CREDIT_MAX`, `INST_AMT_PAYMENT_SUM` appear mechanically).
- **Solution:** compute coverage on the full mean|SHAP| vector (E-2); add a per-decision metric: for the sampled applicants, the share of |SHAP| mass in the top-5 reasons that carries a human phrase. Then write templates for the top uncovered features until the *per-decision* coverage target is met — for what the data supports (some features, e.g. `PREV_CNT_PAYMENT_MEAN`, are hard to phrase honestly; say so rather than invent). **Effort:** M. **Dependencies:** E-2, MS-1. **Acceptance:** report states raw, global-weighted and per-decision coverage with the target explicit.

### X-2 — Stale protected-attribute text and dead templates · **LOW**
See D-5. **Effort:** S.

### X-3 — Reasons built on opaque and proxy-risk features · **LOW**
The top reason in every example is an EXT_SOURCE phrase ("Weak external credit score") — a reason the platform cannot explain further (E-1). Education/occupation/organisation phrases are generated for proxy-risk fields. Not an error; worth a sentence in the model card and a decision on whether proxy-risk fields should be eligible as *reasons*. **Effort:** S.

### X-4 — SHAP explains the raw score · **LOW**
Correct today only because the calibrator is identity; the limitation is already stated. If a non-identity calibrator is ever adopted the explanation becomes monotone-only. Keep the note.

---

## 15. Governance / "independent validation" issues (concern I)

### G-1 — "Independent validation" is an evidence reader · **HIGH**
- **Evidence:** `governance/validation.py` — every `Dimension` opens a developer-generated JSON under `reports/` and applies a threshold (`json.loads(path.read_text())`, `check(payload)`). It loads **no data and no model** and recomputes **no metric**. Its own docstring says so ("It deliberately re-derives nothing: a validator that recomputes the developer's numbers with the developer's code is … a second opinion from the same brain"). That is *case 2* of the brief. The naming overstates: README ("the independent verdict matrix"), `VALIDATION_MATRIX.md` ("Independent validation verdicts"), `MODEL_VALIDATION_REPORT.md` ("Independent Model Validation Report"), showcase and career bullets ("an independent validation layer that grades itself conservatively"). The latter is a fair description of what it does, but "independent" is not: the same author, the same repository, the same evidence.
- **Do not rename yet** (per instruction). **Proposed solution:** rename to *evidence-consistency gate* (or "validation checklist") and add a *separate*, genuinely recomputing check — `validate_release.py` (EN-1) that loads the frozen artefact + gold + split with **independent minimal code** (plain scikit-learn metrics, no `credit_risk.models.metrics`), recomputes AUC/Brier/log-loss/ECE/threshold cost on validation and the holdout, and compares to the evidence files within a tolerance. Only that second component may be described as verification, and still not as "independent" (same developer).
- **Effort:** M. **Dependencies:** MS-1 (final artefact). **Acceptance:** validator names say what they do; recompute script exits non-zero on a deliberately corrupted evidence file (test); README/showcase wording updated.

### G-2 — Some verdict rules are vacuous or process-only · **MEDIUM**
- **Evidence:** *Leakage control* = PASS **iff ≥ 1 feature was dropped** (zero drops → REVIEW) — a rule that rewards finding something, not being safe; and it covers only the 108 engineered features (V-4). *Threshold / policy* = PASS iff threshold ≠ 0.5. *Hyperparameter optimisation* = PASS for any completed study ("a null result is evidence either way"). *Calibration* = PASS iff |test bias| ≤ 0.01 (an upper bound >10 % of the base rate). *Audit trail* = PASS because a local, git-ignored SQLite DB contains **3 demo predictions**. `run_validation` has an `if/elif/else` whose last two branches return the same string. Eleven PASS out of seventeen therefore mostly certify "the stage ran".
- **Solution:** rename process-only dimensions to "Evidence present" and keep a separate column "Quality gate" with real thresholds (gap, ECE CI, bias CI, coverage, threshold-interval width); delete the dead branch; derive the audit-trail dimension from the Docker smoke run rather than a local DB. **Effort:** M. **Acceptance:** each dimension states whether it checks *existence* or *quality*; thresholds come from config; branch removed.

### G-3 — Two version identifiers for the same champion · **MEDIUM**
`model_versions.version = 34cc075c2c01` is the SHA of `lightgbm.joblib` (the inner pipeline); the model card and runtime manifest identify `97aa2ae684da` (the identity-calibrated wrapper actually loaded by the API). The registry report names `lightgbm.joblib` as the serving artefact, but the runtime manifest serves `lightgbm_calibrated.joblib`. The audit-trail promise "a decision can be re-derived years later from the model and policy that produced it" therefore points at an artefact one hop away from the served one. **Solution:** register the served artefact; keep the inner pipeline hash as a child field. **Effort:** S. **Acceptance:** one id appears in model card, registry, runtime manifest and `/model`.

### G-4 — Pickle artefacts · **LOW**
Disclosed (KNOWN_LIMITATIONS, model card). Keep disclosed; add the library-version manifest (EN-2). Moving to `skops`/ONNX is not worth it for a demo.

---

## 16. Monitoring issues (concern J)

**Verified implemented:** numeric PSI on bins fixed from reference quantiles (`population_stability_index`), categorical PSI, score PSI + mean shift, missingness delta (data quality), schema check, five labelled perturbations. **Labelling:** every simulation row carries `DRIFT SIMULATION - synthetic perturbation, not observed production drift`; section 2 of the report separates held-out evaluation ("genuine", train vs test, a same-distribution sanity check) from operational monitoring ("does not exist"); the API summary and dashboard repeat it; the validator verdict is `SIMULATED`. No production traffic is implied anywhere. This part is **done correctly**.

### M-1 — Perturbations are applied to raw columns without recomputing derived features · **MEDIUM**
- **Evidence:** `monitoring/drift.py:222-246`. `external_score_degradation` lowers `EXT_SOURCE_2` by 0.15 but leaves `EXT_SOURCE_MEAN/MIN/MAX/COUNT` (the model's #1, #8, #13 features) untouched; `income_shock` multiplies `AMT_INCOME_TOTAL` by 0.7 but leaves `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `INCOME_PER_PERSON` unchanged. The scored frame is internally inconsistent, which is why **score PSI is ≤ 0.003 (STABLE) in every scenario** while the declared expectations say "derived ratios and score distribution shift" and "score drift should be the largest of all". Both are unmet; the row is nonetheless `Detected: yes` because feature PSI alone satisfies the OR in `detected = psi>0.10 or cat_psi>0.10 or |mean_shift|>0.002 or missingness>0.05`. The 0.002 mean-shift cut-off is arbitrary. The simulation therefore shows that *input* drift is detected (true) but not that the *score* responds (untested), and the report's "expected to trip" text overclaims.
- **Solution:** recompute derived features through the same code path used in serving (`FeatureSpec`/counterfactual recomputation already exists) after each perturbation; keep the expectations but assert them (a perturbation whose stated expectation is not met should report `EXPECTATION NOT MET`); separate "input drift detected" from "score drift detected"; document the thresholds. **Effort:** M. **Dependencies:** MS-1. **Acceptance:** score PSI responds in `external_score_degradation` and `income_shock`; each row reports whether its expectation was met.

### M-2 — Minor · **LOW**
The held-out feature table includes `AGE_YEARS`, which the model no longer uses; only the top 8 PSI rows are shown; PSI features are not weighted by SHAP importance. The validator text "never will in its current form" is more emphatic than needed. **Effort:** S.

---

## 17. Portfolio / documentation issues

Scope check against the "do not turn it into a fake banking system" requirement — **passes**:

| Concept | Claimed? | Evidence |
| --- | --- | --- |
| Basel PD / regulatory PD | **No** — repeatedly denied | README, model card, KNOWN_LIMITATIONS §1, API `TARGET_DEFINITION` |
| LGD, EAD, Expected Loss | **No** — "no expected-loss figure is possible and none is produced" | model card |
| IFRS 9, regulatory capital | not mentioned | grep |
| Fraud detection | not mentioned | grep |
| Real approval decisions | **No** — all actions "SIMULATED"; model card prohibits | policy JSON disclaimer |
| Regulatory compliance | **No** — denied in README, card, CONTRIBUTING | |
| Residual loose wording | "missed default" in cost text (T-4) | LOW |

### P-1 — The portfolio story under-states the two biggest dependencies · **MEDIUM**
The showcase says the gain "comes almost entirely from the relational history" and lists "sex/age/family status excluded". It does not say that roughly 2.4 AUC points depend on three opaque external scores (E-1) or that age is recoverable from the remaining inputs (F-1). A reviewer who finds this themselves will discount the otherwise honest presentation. **Solution:** after the P0 work, add a short "Dependencies and proxies" panel to README/showcase with the measured numbers. **Effort:** S.

### P-2 — Too many entry points · **LOW**
Two Word reports (Part A, Part B), a 14-page and a 189-page PDF, an English final report, `MODERNISATION_REPORT.md`, README, showcase README and career packaging all restate headline numbers. Each is generated, but they will all go stale after the hardening (D-1). **Solution:** designate README + model card + one executive PDF as canonical; regenerate the rest from the same evidence or archive them under `reports/final/archive/`. **Effort:** S–M.

### P-3 — Live demo unpublished; counts must be consistent before publishing · **LOW**
Showcase says "Not published yet". Publish only after D-1/D-7 are fixed. **Effort:** S.

---

## 18. Proposed remediation roadmap

All items obey: no new model families without a scientific reason, no neural networks, no RAG/agents, no fake dates/traffic/LGD/EAD, no compliance claims, `legacy_v0/` untouched, "DEMONSTRATION ONLY" retained.

### Dependency order (why this order)

```
EN-8 + MS-2 (fix tuning/bagging)  ─┐
F-1  (feature policy: drop EMPLOYED_LIFE_RATIO, proxy report) ─┤
V-4  (availability matrix over all inputs; ambiguous groups)  ─┴─▶ MS-1/MS-4 (single pre-registered CV selection, incl. EXT ablation E-1)
                                                                       │
                                  EN-2 (retrain in locked env) ◀───────┤
                                                                       ▼
                              T-1/T-2 (threshold on final scores, interval, costed policy) ─▶ C-1 calibration CIs
                                                                       ▼
          F-2/F-3 fairness before/after + CIs · X-1/E-2 full SHAP & coverage · M-1 perturbation fix
                                                                       ▼
                       G-1/G-2/EN-1 (recompute gate, honest names, run_pipeline/validate_release) · V-1/V-2/D-* docs regenerate
```

### P0 — must fix (scientific protocol and claims)

| # | Task | Issue(s) | Effort |
| ---: | --- | --- | --- |
| 1 | Fix the tuning refit (carry fixed params), re-run tuning/compare the exact artefact with paired CIs; set `subsample_freq` explicitly | MS-2, EN-8 | M |
| 2 | Feature-policy v2: remove `EMPLOYED_LIFE_RATIO`; test that no derived feature references an excluded column; proxy-recoverability report; extend proxy monitoring | F-1 | S–M |
| 3 | Extend the availability matrix to all model inputs; group-ablate ambiguous groups (documents, phone change, enquiries) | V-4 | M |
| 4 | One pre-registered repeated-CV selection on the final feature set (LightGBM base/regularised, XGBoost, CatBoost, logistic; scorecard as reference), paired CIs, rule includes gap + calibration; promote winner; retrain in the locked environment with library versions recorded | MS-1, MS-3, MS-4, EN-2 | L |
| 5 | EXT_SOURCE ablation in the same harness; full SHAP vector and group roll-up persisted | E-1, E-2 | S–M |
| 6 | Re-derive the threshold on the final scores with a bootstrap interval; cost the three-band policy (or relabel the 36.3 %); `policy-v2` | T-1, T-2, T-3 | M |
| 7 | "Reporting holdout" language everywhere (generators + hand-written docs); CIs on headline holdout metrics | V-1, V-2 | S–M |
| 8 | Rename/re-scope "independent validation"; add a recomputing release check; drop vacuous PASS rules | G-1, G-2 | M |
| 9 | Provide `run_pipeline.py` / `validate_release.py` or remove the dead CI lane and CONTRIBUTING references; make `train` consume the selection output | EN-1 | M |

### P1 — strongly recommended

| # | Task | Issue(s) | Effort |
| ---: | --- | --- | --- |
| 10 | Fairness before/after the policy; CIs for all subgroup metrics; group reliability; one intersectional table | F-2, F-3, C-1 | M |
| 11 | Per-decision and full-model reason-code coverage; templates for the top uncovered features; remove stale protected-attribute text | X-1, X-2, D-5 | M |
| 12 | Recompute derived features in drift perturbations; assert stated expectations; separate input-drift from score-drift detection | M-1 | M |
| 13 | Registry/model-card version unification; rename the identity-calibrated artefact | G-3, C-2 | S |
| 14 | Replace hard-coded counts in `before_after.py` with code-derived values and content-aware checks; doc-consistency test | D-1, D-3, D-4, D-6 | S–M |
| 15 | Slow lane in CI (manual/scheduled); import-test every script; tests for `gold/silver/splits` | EN-3 | M |
| 16 | Record train-only vs train+validation refit decision (ADR) | MS-5 | S |
| 17 | Record raw-zip SHA and gold digest; verify in `validate_release.py` | EN-6 | S |

### P2 — portfolio polish

| # | Task | Issue(s) | Effort |
| ---: | --- | --- | --- |
| 18 | "Dependencies and proxies" panel in README/showcase with the measured numbers; correct "paired-bootstrap selection", "excluded from the model" and "independent" wording | P-1, D-7 | S |
| 19 | Consolidate canonical documents; archive duplicates; move V0-era evidence under `reports/legacy/` | P-2, EN-7 | S–M |
| 20 | Residual wording ("missed default"); `Infinity` → `null` in policy JSON; document the API trust boundary; `make lint` parity with CI | T-4, EN-5, EN-7 | S |
| 21 | Publish the demo only after items 7, 14 and 18 | P-3 | S |

### OPTIONAL — only if scientifically justified

- **Monotonic constraints** on the few features with an unambiguous direction (e.g. `EXT_SOURCE_*`, instalment lateness) — a recognised scorecard-world control that would also reduce overfitting and strengthen explanations. Justify with a CV comparison; drop if it costs > 0.002 AUC.
- **Explainable Boosting Machine (GAM) as the intrinsically interpretable challenger** next to the WoE scorecard — only if a reviewer would otherwise ask "why not a glass-box model?". It is a scientific reason, not a complexity add.
- **Nested resampling for the threshold** (outer CV chooses the interval) if T-2's interval is still wide on OOF scores.
- **Running the assistant's LLM path once**, or removing the claim that it exists beyond the evidence-only mode. Not a priority.

**Explicitly rejected:** pseudo-dates / out-of-time splits, reject inference, LGD/EAD/Expected-Loss, IFRS 9, regulatory-capital framing, additional model families beyond those already benchmarked, neural networks, transformers, RAG, agents, an LLM decision component, fake production traffic.

---

## Appendix A — How the numbers in §3 were verified

- **Metrics:** `scratchpad/verify.py` loaded `artifacts/models/{lightgbm,lightgbm_tuned,lightgbm_calibrated,scorecard}.joblib`, read `data/gold/application_features.parquet` and `splits.parquet` through the project's own loaders, and recomputed ROC-AUC, Brier, log-loss, calibration bias and the threshold-0.097/0.5 costs with scikit-learn. **This scored the reporting holdout** (to re-verify the published test figures); no decision was taken from it. SHA-256 prefixes: `lightgbm` `34cc075c`, `lightgbm_tuned` `8526a5bf`, `lightgbm_calibrated` `97aa2ae6`, `scorecard` `17336feb` — matching the reports.
- **Inputs / exclusions:** read from the unpickled `ColumnAligner.columns_` (229, none of the four excluded columns).
- **Tests and checks:** `pytest -m "not slow"` → 446 passed, 27 warnings (52 s); `pytest -m slow` → 20 passed (26 s); `pytest --cov` → 81.63 %; `ruff check src/credit_risk api database scripts tests` → all passed; `mypy` → no issues in 61 files. `gh run list`: the two latest `main` runs succeeded. The working tree was clean before and after.
- **Leakage bound check:** DuckDB over `data/bronze/*.parquet` for maxima of the relative-day columns.
- **Counts:** routes by `grep "@app\."`, dashboard sections from `SCREENS`, matrix rows from `feature_availability_matrix.csv`.

## Appendix B — Indicative experiments (not committed; validation split only unless stated)

These exist to size the issues, not to replace the protocol fixes. They used the repository's own pipeline builder, seed 42 and the baseline parameters; none reads test labels except the verification in Appendix A.

| Experiment | Result |
| --- | --- |
| Paired bootstrap, baseline vs tuned LightGBM, validation, 1,000 resamples | baseline − tuned = +0.00162, 95 % CI [+0.00014, +0.00318] |
| Final-feature-set field: XGBoost / CatBoost / logistic vs LightGBM, validation | 0.78145 / 0.77794 / 0.77036 vs 0.78248; paired Δ +0.0010 [−0.0013, +0.0029] / +0.0045 [+0.0021, +0.0068] / +0.0121 [+0.0087, +0.0157]; gaps 0.107 / 0.018 / 0.002 |
| Ablation, validation AUC | baseline 0.78248 · minus `EMPLOYED_LIFE_RATIO` 0.78148 · minus all 7 EXT_SOURCE inputs 0.75828 |
| Proxy recoverability from the 229 serving inputs (train → validation) | `AGE_YEARS` R² = 0.966; `CODE_GENDER` AUC = 0.902; `EMPLOYED_YEARS / EMPLOYED_LIFE_RATIO` vs age correlation 1.0000 |
| Threshold stability: bootstrap of the validation cost optimum, 300 resamples | median 0.086; 95 % interval [0.076, 0.102]; within 1 % of the minimum cost for 0.074–0.108 |

Single seed, single split, LightGBM defaults — treat each as a pointer, not a measurement. The roadmap replaces them with repeated-CV results and intervals.
