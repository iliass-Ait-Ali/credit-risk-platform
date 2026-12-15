# KNOWN LIMITATIONS

This file is deliberately blunt. It is the honesty ledger of the project and takes precedence
over any marketing language elsewhere in the repository. Every limitation stays listed until it
is genuinely removed — and then it moves to the "resolved" section with the evidence that
resolved it.

Last updated: 2026-08-19.

---

## 1. What the target actually means

- `TARGET = 1` in the Home Credit dataset means the client had **late payment beyond X days on
  at least one of the first Y instalments** of the loan. It is an *early payment-difficulty*
  flag, **not** a Basel-style default, not a charge-off, not a 90-days-past-due definition.
- Therefore the platform says **"probability of payment difficulty"**, never "probability of
  default", and never "PD" in the regulatory sense.
- There is no LGD, no EAD, no exposure amount at risk, and therefore **no expected-loss engine**
  is possible from this data. Any monetary figure shown anywhere in this project is a simulation
  driven by a configurable, invented cost matrix.

## 2. Data limitations

- **No absolute dates.** All time fields are relative day offsets. Applications cannot be
  ordered on a calendar, so **out-of-time validation is impossible** (see ADR-005). Any claim of
  temporal stability in this project would be fabricated.
- **One geography, one lender, one period.** The sample is a snapshot from a single institution.
  Nothing generalises to another portfolio.
- **Public, pre-cleaned Kaggle extract.** Real underwriting data would carry rejected
  applications, manual overrides, and bureau pulls this extract does not contain.
- **Reject inference is impossible.** The dataset contains only accepted applicants, so the
  model is trained on a survivorship-biased population. No reject-inference technique is
  applied, and none could be validated here.
- **`EXT_SOURCE_1/2/3` are opaque.** The three strongest predictors are undocumented external
  scores. Their construction is unknown, so their availability at scoring time, their own
  fairness properties, and their stability cannot be audited. This is a material explainability
  gap that no amount of SHAP fixes. The dependence is measured (`reports/ablation/ablation.md`):
  without the 7 EXT_SOURCE inputs, validation AUC falls by 0.0242 (paired 95% CI 0.0197–0.0290;
  5-fold CV 0.0251 ± 0.0026), and those 7 of 229 inputs carry 21% of total mean |SHAP|
  (`reports/explainability/importance_groups.csv`).
- **`DAYS_EMPLOYED` sentinel.** 365,243 is a placeholder, not a value; it occupies **18.01%**
  of applications (measured, `reports/data/bronze_report.md`). V0 replaced it with a median
  computed on the full table; V2 treats it as an explicit sentinel.
- **History coverage is partial.** Only ~85% of history rows belong to applicants in
  `application_train` (the rest belong to the unlabelled `application_test` population), and
  ~11% of credit-card contracts cannot be linked back to a row in `previous_application`. Every
  applicant-level aggregate must therefore be null-safe: "no bureau history" is a legitimate
  state, not a data error, and must not be silently imputed as zero risk.

## 3. Legacy V0 limitations (verified, kept for the record)

- **Pre-split leakage**: imputation medians, the `DAYS_EMPLOYED` replacement and label-encoder
  mappings were fitted on all 307,511 rows before splitting. Measured effect on test ROC-AUC:
  **0.771109 → 0.770339 (−0.00077)** when redone leakage-free. Small, but the V0 number is
  optimistically biased and must be reported as such.
- **The V0 score is not a probability**: mean predicted score 0.3920 vs observed event rate
  0.0807 (bias **+0.311**), caused by `class_weight='balanced'` with no recalibration.
- **Threshold 0.50 is arbitrary** — no cost analysis, no business rationale.
- **Hyperparameter tuning never happened**: the V0 `RandomizedSearchCV` raised on all 60 fits;
  the "optimised" model was never fitted, yet tuning is claimed as a delivered skill.
- **SMOTE artefact is dead weight**: `X_train_balanced.csv` (475 MB) was generated and never
  used for training.
- **Cross-validation artefact is unreliable**: V0 CV ran on a sub-sample with a different
  protocol from the final fits.
- **No reusable inference path**: scoring a raw applicant requires re-running notebook cells in
  order. There is no persisted preprocessing pipeline.
- **97% of the dataset unused**: six relational tables (~2.4 GB) were never read.
- **`src/` is largely dead and partly wrong**: `DataLoader.load_application_train()` is called by
  a notebook but does not exist; `CREDIT_DURATION_YEARS` in `src/feature_engineering.py`
  disagrees with the formula the notebook actually used; `config.py` is imported by nothing.
- **No version control**: the project has no `.git` directory, so no development history exists.
- **Documentation contradicts runtime** in ~10 places (MLP, stacking, under-sampling, a
  non-existent `04_Optimization.ipynb`, `pytest tests/` with no tests, a wrong data path).

## 4. Limitations of the V2 platform itself

- **Not production software.** This is a portfolio-grade demonstration. It is not connected to a
  lender, has never scored a real applicant, and has no operational history.
- **Not regulatory compliant.** No IFRS 9 / Basel / SR 11-7 / EU AI Act conformity is claimed or
  evidenced. The governance artefacts are *governance-aware*, not certified.
- **Simulated decisions.** ACCEPT / MANUAL_REVIEW / DECLINE are simulated policy outcomes. The
  dataset contains no lender underwriting policy, no pricing, and no approval history.
- **Simulated monitoring.** With no live traffic, drift and performance monitoring run on
  held-out or deliberately perturbed data. Every such output is labelled `SIMULATED` or
  `DRIFT SIMULATION`. There is no observed production drift in this project.
- **Fairness cannot be established.** Subgroup metrics can be computed on the attributes the
  dataset happens to contain (gender, age band, education, family status, income band, region
  proxies). This is *not* a fairness certification: protected attributes are incomplete, the
  legal framework varies by jurisdiction, and disparate-impact analysis requires context the
  data does not provide. The project will never state "the model is fair".
  Measured on the V0 champion, subgroup behaviour already differs materially — e.g. simulated
  rejection rate 41.5% for men vs 24.8% for women, and 50.2% for under-30s vs 12.8% for 60+.
  These gaps are documented, not resolved.
- **Determinism has limits.** Seeds are fixed everywhere, but LightGBM/XGBoost results can vary
  with thread count and hardware. Exact bit-reproducibility is only guaranteed for *scoring*
  persisted artefacts, which is what the baseline check verifies.
- **`joblib`/pickle artefacts are executable.** Loading a model artefact executes code. Only
  artefacts produced by this repository should ever be loaded. This is documented rather than
  solved; a safer serialisation format is not in scope.
- **Counterfactual explanations are not causal.** Changing an input and re-scoring shows model
  sensitivity, not the real-world effect of that change on repayment behaviour.
- **The GenAI analyst (if built) makes no decisions.** It explains structured evidence and must
  answer "unavailable" when evidence is missing.

## 5. Limitations of the V2 feature layer

- **History is absent for a large minority of applicants.** Coverage against the 307,511
  modelling applicants: bureau 85.7%, previous applications 94.6%, instalments 94.8%, POS/cash
  94.1%, but bureau monthly balances only **30.0%** and credit cards only **28.3%**. Any model
  relying on the revolving-credit features is effectively using them for under a third of the
  population. Absence is represented as NULL, never zero (ADR-015).
- **Several aggregates are undefined for most of the applicants who do have history.**
  `BUREAU_ANNUITY_SUM` is null for 61.3% of covered applicants, `CC_MIN_PAYMENT_RATIO_MEAN` for
  32.5%, `BUREAU_AMT_OVERDUE_MAX` for 30.4%. These are source-data gaps, not computation errors.
- **Availability analysis is only as good as the data dictionary.** `EXT_SOURCE_1/2/3` remain
  unauditable (§2), and the bureau file's own refresh cadence is only partially observable — the
  one measurable violation (`DAYS_CREDIT_UPDATE` up to +372 days, 17 rows) was found and the
  affected feature dropped, but a systematically stale bureau pull would not be detectable here.
- **87 features is a deliberate ceiling, not an optimum.** The Home Credit literature routinely
  generates thousands of automated aggregates. This layer stops at features that can be named,
  justified and unit-tested. Whether the extra thousands would add discrimination is an open
  question this project does not answer.

## 6. Limitations found by building the platform

Each of these was discovered by a test or a validator during construction, not anticipated:

- **The champion memorises the training split.** Train-validation ROC-AUC gap 0.0794. It
  generalises fine (validation 0.7825 vs test 0.7807), but the gap is real and the
  independent validator flags `Discrimination` as `REVIEW` because of it. No tuning was run
  to close it.
- **Calibration was unnecessary and nearly went wrong.** Selecting on in-sample validation
  metrics chose isotonic regression, which reports a *perfect* in-sample ECE of 0.000000 and
  has the **worst** test log-loss of the three methods. Out-of-fold selection chose no calibrator at
  all. Anyone reading only the in-sample column would ship the most overfitting option.
- **Reason-code coverage is 31.4%.** Two thirds of model features fall back to a mechanical
  sentence naming the feature. That is honest but not good, and it is a ceiling on how much
  of a decision can be narrated.
- **Demographic attributes are excluded from the model, but proxies remain.** Since feature
  policy v1 (`configs/feature_policy.yaml`) sex, age, date of birth and family status are
  excluded from fitting and serving and used only for subgroup diagnostics. Education,
  income and regional density are kept and monitored as proxy-risk fields, so excluding the
  direct attributes does not make the model blind to them and is not a fairness control.
- **Categorical drift was invisible until a simulation caught it.** The first monitoring
  implementation measured only numeric PSI and missed a perturbation that reclassified 30%
  of applicants into a different education band. Categorical PSI was added in response.
- **Tuning gave a null result on the metric it optimised.** 25 Optuna trials improved
  cross-validated AUC by +0.0094 on a subsample and moved full-split validation AUC by
  -0.0016 (inside the noise floor). The champion was not swapped. What the search did achieve
  was a 65% reduction in the train-validation gap (0.0794 to 0.0275), which is a different claim.
- **The assistant's language-model path has never run.** No API key was configured, so every
  answer produced in this repository came from the deterministic evidence template. The
  generation branch is written and its prompt is asserted in tests, but it is unexercised.
- **Unit tests still run on SQLite only.** The Postgres path is exercised by the Docker smoke
  run, not by the pytest suite.
- **The audit trail has no retention policy.** Prediction events accumulate indefinitely. A
  real deployment would need a retention schedule and a deletion path, neither of which
  exists here.

## 7. Resolved

| Limitation | Resolved by | Evidence |
| --- | --- | --- |
| V0 headline metrics were never machine-verified | Phase 1 baseline reproduction | `reports/baseline/baseline_report.md` §3 — all six exact to 16 dp |
| No provenance for the frozen artefacts | SHA-256 digests recorded per artefact | `reports/baseline/baseline_metrics.json` |
| Metric definitions duplicated across four notebooks | one canonical metric module | `src/credit_risk/models/metrics.py` + 24 unit tests |
| Console output crashed on Windows cp1252 | UTF-8-safe logging | `src/credit_risk/utils/logging.py` |
| Three conflicting dependency declarations | single `pyproject.toml` | ADR-009 |
| 97% of the dataset unused | bronze + silver layers | `reports/data/silver_report.md` |
| No leakage analysis of any kind | declarative availability matrix | `reports/feature_availability_matrix.csv` |
| Uncalibrated score presented as a probability | class weighting removed; calibration tested out-of-fold | `reports/calibration/` — test bias −0.0003 |
| Arbitrary 0.50 threshold | expected-cost minimisation + sensitivity analysis | `reports/decisioning/` — 0.0970 |
| No reusable inference path | persisted pipeline + contract check | `reports/validation/inference_contract.json` |
| No tests at all | 466 automated tests (446 fast, 20 slow) | `pytest -q` |
| Documentation contradicting the code | every report generated from evidence files | `reports/final/before_after.md` |
| 97% of the dataset unused (six relational tables, 2.4 GB) | bronze + silver layers | `reports/data/silver_report.md` — 58.5M rows reduced to 87 applicant-level features |
| No leakage analysis of any kind | declarative availability matrix | `reports/feature_availability_matrix.csv` — 88 features assessed, 1 dropped on measured evidence |
| Docker stack never built; Postgres path untested | built and run on Docker 29.7 with Postgres 16 + Alembic; smoke test passes; audit rows survive an API + Postgres restart (2026-10-05) | `scripts/docker_smoke.py` |
| Postgres rejected the policy's `Infinity` band edge (SQLite had accepted it) | non-finite floats serialise as `null` at the engine | `tests/unit/test_database.py::TestJsonSafety` |
| Report artefact paths written with Windows backslashes, broke the Linux image | `as_posix()` in every writer; loader normalises | `reports/*/*.json` |
| `/ready` answered 200 while not ready, so the container healthcheck could never fail | 503 when not ready | `tests/e2e/test_api.py::TestReadinessStatusCode` |
| Fresh `uv.lock` (pandas 3) silently stopped detecting text columns | `is_text_dtype` helper replaces `dtype == object` | `src/credit_risk/utils/dtypes.py` |
| Container installed unpinned dependencies | Dockerfile runs `uv sync --frozen`; image reports pandas 3.0.6 / scikit-learn 1.9.1 / lightgbm 4.7.0, identical to the tested environment | `Dockerfile`, `uv.lock` |

## 8. Limitations of the CrediFlow customer portal

The portal (`frontend/`, `api/portal*.py`, `src/credit_risk/lending/`) is a working
**demonstration**, not a lending product. Found while building it:

- **The V1 champion cannot serve a consumer form.** Given only the fields the form collects
  (most of its 234 inputs null: bureau history, external scores, housing attributes), it scored *every* profile at 2-6% risk and
  returned ACCEPT - including a 5,000 MAD/month earner asking 400,000 MAD, whose instalment
  exceeds their income - and its top "reasons" were artefacts of missing data
  (`DAYS_REGISTRATION raises the score`). It is therefore not used by the portal.
- **The form-only model is weak, on purpose reported as such.** Trained on the same Home
  Credit Cash-loan split from five scale-free inputs, held-out test ROC-AUC is **0.605**
  (V1 champion: 0.781). Instalment-to-income alone gives 0.515; logistic regression on the same
  inputs 0.584. Employment length carries ~80% of its gain. It ranks risk modestly (observed
  default 6.0% / 10.1% / 13.7% in its three bands against 8.3% overall) and nothing more.
- **So the model never declines.** Declines come only from written, checkable rules
  (`lending/policy.py`: instalment <= 40% of assessed income, term and employment limits). The
  model prices the lower 92% and routes the riskiest 8% to a person.
- **A tempting feature was removed because it measured the lender, not the borrower.**
  `CREDIT_TERM` (instalment / credit) carried 71% of an earlier model's gain and gave an AUC of
  0.686, but it encodes Home Credit's own product and pricing tiers: predicted risk halved
  between a 36- and a 48-month term. For a customer who simply picks a term it is meaningless.
- **Units are an assumption.** The Home Credit release does not state whether income is monthly
  or annual or in which currency. The ratios behave as if income and instalment are both
  per-month (median instalment-to-income 0.18, median term ~20 months), and the portal feeds
  them that way. MAD-denominated Moroccan consumer loans are out of the training distribution.
- **No bureau, no identity, no money.** No credit-bureau lookup, KYC, payment rail or e-signature
  exists. "Disbursed", "paid" and "signed" are labels in a database. The pricing card
  (9.5 / 10.5 / 12.5%) and every policy threshold are invented product assumptions.
- **Marital status and dependants are collected but unused** in any decision, deliberately; age
  only bounds the maximum term. The national ID is never stored (last three characters only).
- **The review queue has no UI.** Manual review is resolved through `/v1/admin/...`, guarded by a
  shared key from the environment (`CREDIFLOW_ADMIN_KEY`), and is disabled when it is unset.
- **Sessions are server-side cookies with no rate limiting beyond a per-account lockout** (5
  failures, 15 minutes). There is no password reset, e-mail verification or MFA.
- **Browser coverage is manual.** The journey was driven end to end in Edge through the DevTools
  protocol (desktop and phone width); there is no automated browser test in CI.
