# DECISIONS

Architecture Decision Records. One entry per consequential choice, with the alternatives that
were rejected and why. Superseded records are kept, never deleted.

Format: `ADR-nnn — title` · Date · Status · Context · Decision · Consequences · Alternatives rejected.

---

## ADR-001 — Preserve Legacy V0 in place rather than moving it
**2026-08-19 · Accepted**

**Context.** The mission requires a clear V0/V2 split without destroying evidence. The V0
notebooks import `from src.data_processing import ...` with `sys.path.append(parent)`; moving
`src/*.py` under `legacy/` would break those imports and rewrite the historical record.

**Decision.** The existing tree stays byte-identical. V2 lives in new locations
(`src/credit_risk/`, `scripts/`, `configs/`, `tests/`, `reports/baseline/`). Ownership of every
legacy artefact is documented in `LEGACY_V0.md`.

**Consequences.** `src/` temporarily holds both the legacy flat modules and the `credit_risk`
package. Packaging resolves this: `pyproject.toml` declares `include = ["credit_risk*"]`, so the
legacy modules are not part of the distributable package. V0 artefacts are read-only inputs to
`credit_risk.data.legacy`, which never writes to `data/processed/` or `models/`.

**Rejected.** (a) `git mv` to `legacy/` — breaks notebook imports, no VCS exists to record the
move; (b) deleting dead V0 code — destroys audit evidence the report depends on.

---

## ADR-002 — Freeze the V0 baseline by re-scoring, not retraining
**2026-08-19 · Accepted**

**Context.** Phase 1 requires a "mathematically and computationally trusted" V0 baseline. The
V0 notebooks cannot be re-executed faithfully: `DataLoader.load_application_train()` is called
but does not exist, cell execution counts are interleaved, and no environment lock survives.

**Decision.** `scripts/reproduce_baseline.py` reproduces V0 **evaluation** — it loads the frozen
splits and the persisted estimators and recomputes every metric — and explicitly declares in its
own report that V0 **training** is not reproduced.

**Consequences.** The baseline is exact (all six documented metrics match to 16 decimal places)
and cheap (21 s). It cannot detect a training-time defect that is invisible in the artefacts;
the known training-time defects are documented instead (leakage, failed tuning, unused SMOTE).

**Rejected.** Re-running the notebooks — would produce different numbers on Python 3.13 with
different library versions and would overwrite the frozen artefacts the audit depends on.

---

## ADR-003 — Verification with a hard tolerance, not eyeballing
**2026-08-19 · Accepted**

**Context.** V0 documentation asserts metrics that were never machine-checked.

**Decision.** Expected values live in `configs/baseline.yaml` with `tolerance: 1e-9`. The script
exits non-zero on any breach, and `tests/model/test_baseline_regression.py` fails if the record
is missing or degraded. Observed deltas are exactly 0.0.

**Consequences.** Any future change that perturbs the frozen artefacts is caught immediately.
The tolerance is tight enough to catch a silent artefact swap and loose enough to survive
float-formatting round-trips through JSON/YAML.

---

## ADR-004 — Keep the V0 70/15/15 stratified split as the canonical protocol
**2026-08-19 · Accepted**

**Context.** V2 needs one canonical split. Reusing V0's makes the before/after comparison
meaningful; changing it makes every V0 number incomparable.

**Decision.** `configs/experiment.yaml` fixes seed 42 and 70/15/15 stratified. The V2 split will
be rebuilt from raw with the same protocol on `SK_ID_CURR`, so V0 and V2 rows correspond.

**Consequences.** The comparison stays honest. The split is random, not chronological — see
ADR-005.

**Rejected.** A fresh 80/10/10 or k-fold-only protocol — would make the before/after table
non-comparable for no scientific gain.

---

## ADR-005 — No out-of-time validation: declared unavailable, not simulated
**2026-08-19 · Accepted**

**Context.** Credit-risk practice expects out-of-time validation. The public Home Credit release
carries only *relative* day offsets (`DAYS_BIRTH`, `DAYS_DECISION`, …) anchored to each
application; there is no absolute application date, so applications cannot be ordered on a
calendar.

**Decision.** Out-of-time validation is reported as **NOT AVAILABLE** in the validation matrix.
No synthetic "production date" will be invented.

**Consequences.** Temporal robustness cannot be evidenced; the governance verdict must stay
conservative. Relative recency features remain valid *within* an applicant's own history.

**Rejected.** Deriving a pseudo-date from `SK_ID_CURR` ordering or `DAYS_DECISION` — would
manufacture a temporal claim the data cannot support.

---

## ADR-006 — One canonical metric module
**2026-08-19 · Accepted**

**Context.** V0 recomputed metrics in four notebooks with subtly different code, which is how
documentation and reality diverged.

**Decision.** `credit_risk.models.metrics` is the single implementation: ROC-AUC, PR-AUC, Brier,
log-loss, KS, Gini, the confusion family, deciles/lift/gains, bootstrap CIs, and a calibration
summary. It validates its inputs (binary target, scores in [0,1], matching shapes) and raises
rather than silently coercing.

**Consequences.** Baseline, benchmark, calibration, validation and monitoring all report
identical definitions. Unit tests assert closed-form values, so the definitions cannot drift.

---

## ADR-007 — `calibration_bias` is a first-class metric
**2026-08-19 · Accepted**

**Context.** The V0 champion's mean score (0.3920) is 4.9× the observed event rate (0.0807)
because of `class_weight='balanced'`, yet the V0 documentation calls the output a probability.

**Decision.** Every `ClassificationReport` carries `mean_predicted_score` and
`calibration_bias`. The baseline report devotes a section to the warning, and a regression test
asserts the bias is present and documented rather than quietly dropped.

**Consequences.** No artefact of this platform can present a raw weighted score as a
probability without the bias appearing next to it. Until Phase 9, platform language is
"risk score", never "probability of default".

---

## ADR-008 — Repository root discovery instead of hard-coded paths
**2026-08-19 · Accepted**

**Context.** V0 notebook outputs embed `C:\Users\...\Desktop\copilote analytics project`, a path
that no longer exists; `COMMANDS.md` documents a data path that is wrong.

**Decision.** `credit_risk.config.paths.PATHS` derives everything from the package location, or
from `$CREDIT_RISK_ROOT` when set (needed for Docker). No module may hard-code an absolute path.

**Consequences.** The platform is portable across machines and containers without edits.

---

## ADR-009 — Python 3.13 environment, single `pyproject.toml`
**2026-08-19 · Accepted**

**Context.** `requirements.txt` pins pandas 2.1.4 / numpy 1.26.2 / scikit-learn 1.3.2, which
conflict with the Python 3.13 interpreter that actually produced the V0 artefacts (pandas 2.2.3,
numpy 2.0.2, scikit-learn 1.8.0); `requirements_share.txt` is a third, different set.

**Decision.** `pyproject.toml` becomes the single dependency source of truth with floor
constraints matching the verified working environment. The two legacy requirements files stay on
disk as V0 evidence and are labelled as such in `LEGACY_V0.md`.

**Consequences.** One install path (`pip install -e ".[dev]"`). Exact pinning is deferred to the
Docker phase, where a lock file has somewhere to live.

---

## ADR-010 — Create directories when their phase lands
**2026-08-19 · Accepted**

**Context.** The target architecture lists ~20 directories. Creating them all immediately
produces an impressive-looking but empty tree.

**Decision.** Only `config/`, `data/`, `models/`, `utils/` exist under `src/credit_risk/` today,
because only those have working code. `validation/`, `features/`, `pipelines/`, `calibration/`,
`scorecard/`, `decisioning/`, `explainability/`, `fairness/`, `monitoring/`, `governance/`,
`tuning/` arrive with their phases.

**Consequences.** The tree always reflects what exists. The target layout stays documented in
`PROJECT_MASTER_PLAN.md` §2.

---

## ADR-011 — DuckDB + Parquet for the relational layer
**2026-08-19 · Accepted**

**Context.** The six history tables hold 58.5 M rows in 2.5 GB of CSV; `installments_payments`
alone is 690 MB / 13.6 M rows. V0 never touched them, and the obvious reason is that the naive
pandas route does not fit comfortably in memory next to a model.

**Decision.** Bronze is Parquet (zstd), and all relational aggregation runs in embedded DuckDB
SQL. No history table is ever fully materialised in Python memory.

**Evidence** (`reports/data/bronze_report.md`, one run; absolute numbers vary between runs, the
ratios do not):

| | DuckDB (Parquet) | pandas (CSV) |
| --- | ---: | ---: |
| applicant-level aggregation over `bureau` | 0.08 s | 4.21 s |
| resident-memory delta | 9 MB | 240 MB |
| DataFrame footprint | — | 473 MB |

Both engines return the same 305,811 applicant groups. A full rebuild of all eight tables
peaks at **623 MB** resident memory for 2.5 GB of input (151 MB when the Parquet files already
exist and only profiling runs), and Parquet shrinks the zone from 2.50 GB to 0.52 GB
(×4.8 overall, ×31.7 on `bureau_balance`).

**Consequences.** Silver aggregates can be expressed as grouped SQL with predicate/projection
pushdown, which also makes them reviewable as text. DuckDB becomes a hard dependency of the
feature build (it is not needed for inference). Feature logic lives in SQL rather than pandas,
so its unit tests assert against small fixture tables rather than DataFrame internals.

**Rejected.** (a) chunked pandas — 5–50× slower and needs manual partial-aggregate merging for
every statistic; (b) Polars — comparable performance, but adds a second DataFrame API alongside
the pandas that scikit-learn and the model layer already require; (c) Spark — operationally
absurd for 2.5 GB on one machine.

---

## ADR-012 — Bronze is a faithful copy, not a cleaned one
**2026-08-19 · Accepted**

**Context.** It is tempting to fix sentinels, cast types and drop junk during the CSV→Parquet
conversion. That would make bronze un-auditable against raw.

**Decision.** Bronze changes storage only: same rows, same columns, same values, with DuckDB
inferring types from the *whole* file (`sample_size=-1`, because a 1,000-row sample mistypes
sparse columns such as `bureau_balance.STATUS`). Sentinels are **counted and reported**, never
altered. Cleaning starts at silver.

**Consequences.** `tests/integration/test_bronze.py` can assert row-count parity between raw and
bronze, and the sentinel share (`DAYS_EMPLOYED = 365243` on 18.01% of applications) is a
measured fact in the manifest rather than a remembered one.

---

## ADR-013 — Declared grain is verified, not trusted
**2026-08-19 · Accepted**

**Context.** Every published description of this dataset asserts primary keys. V0 assumed them.
An assumed key that is actually duplicated silently multiplies rows in a join.

**Decision.** `raw_tables.py` declares grain, keys and foreign keys; `build_bronze.py` verifies
each declaration against the data and records `PASS` / `FAIL` / `NOT_DECLARED` in the manifest.
Where no key exists, the spec says so explicitly — `installments_payments` has no natural
primary key, since an instalment can be re-versioned and paid in several transactions.

**Consequences.** All declared keys verified `PASS` on first run. Row-level *and* key-level
referential integrity are reported separately, which surfaced a real quirk: `credit_card_balance`
links 89.1% of its contracts to `previous_application` but only 71.8% of its rows — the
unlinked contracts carry more monthly history than average. Those rows still carry `SK_ID_CURR`,
so applicant-level aggregates keep them; only contract-level joins would drop them.

---

## ADR-014 — Features are declared once and generate their own SQL and documentation
**2026-08-19 · Accepted**

**Context.** V0's `src/feature_engineering.py` computed `CREDIT_DURATION_YEARS` as
`AMT_CREDIT/(AMT_ANNUITY*12+1)` while the notebook that actually produced the model used
`AMT_CREDIT/(AMT_ANNUITY+1)`. Nothing detected it, because code and documentation were separate
artefacts maintained by hand.

**Decision.** Each silver feature is one `FeatureSpec` object carrying its SQL expression, its
plain-language definition, its aggregation kind, its availability window, its leakage risk and
the decision made about it. `SilverBlock.build_sql()` renders the aggregation from those
objects, and `availability_matrix()` renders `reports/feature_availability_matrix.csv` from the
same objects.

**Consequences.** A feature cannot exist in the data without a row in the matrix, and cannot be
documented without being computed. 87 features across 6 blocks are generated this way. The
declarations are themselves testable: `tests/unit/test_feature_specs.py` asserts unique names, a
closed vocabulary, and that no ratio over a summed denominator lacks a `nullif` guard.

**Rejected.** Hand-written SQL files plus a hand-maintained CSV — exactly the arrangement that
produced the V0 divergence.

---

## ADR-015 — Absent history is NULL, never zero
**2026-08-19 · Accepted**

**Context.** Coverage of the history blocks against the 307,511 modelling applicants is
**bureau 85.7%, previous_application 94.6%, installments 94.8%, POS/cash 94.1%,
bureau_balance 30.0%, credit_card 28.3%**. The convenient move is to left-join and `fillna(0)`.

**Decision.** Silver rows exist only for applicants who actually have history. The gold join
(Phase 2.4) will carry an explicit `HAS_<BLOCK>_HISTORY` indicator alongside the values, and the
imputation choice will be made in the fitted pipeline on train statistics only — never by a
blanket zero.

**Consequences.** Zero-filling would assert "never delinquent, never overdue, zero balance"
about someone with no bureau file at all, which is a materially different statement from "we
have no information". The null profile is published per feature
(`reports/data/silver_report.md` §4) so the imputation decision is made against evidence:
`BUREAU_ANNUITY_SUM` is null for 61.3% of covered applicants, `CC_MIN_PAYMENT_RATIO_MEAN` for
32.5%, `BUREAU_AMT_OVERDUE_MAX` for 30.4%.

---

## ADR-016 — One measured leakage rejection, declared rather than deleted
**2026-08-19 · Accepted**

**Context.** Every relational feature must answer: would this have existed at scoring time?
Most of the Home Credit history is unambiguously historical, but two cases needed measurement.

**Decision.**

- `DAYS_CREDIT_UPDATE` reaches **+372**: 17 bureau rows for 17 applicants were refreshed *after*
  the application date. Any feature built on it is **DROPPED**, and the spec keeps the
  declaration with the measurement so the rejection is auditable.
- `DAYS_CREDIT_ENDDATE` also points forward (max +31,199), but it is the *agreed* end of a
  signed contract — a scheduled date known at application, not an observed outcome.
  `BUREAU_DURATION_MEAN` is therefore **KEPT** and flagged `LOW`.
- `bureau_balance.MONTHS_BALANCE` reaches 0 (610,965 of 27.3M rows). Month 0 is the bureau's own
  reporting month for the application; the seven `BB_*` features are **KEPT** and flagged `LOW`
  with that caveat recorded on each one.

**Consequences.** 88 features declared → 87 kept, 1 dropped, 7 kept-but-flagged. A matrix in
which nothing is ever rejected would be evidence that no analysis happened;
`tests/integration/test_silver.py` asserts that at least one rejection exists and that no
`LEAKAGE`-flagged feature is ever kept.

---

## ADR-017 — `greatest()` is not NULL-safe: lateness needs an explicit CASE
**2026-08-19 · Accepted**

**Context.** `INST_DPD_MEAN` was first written as `avg(greatest(days_late, 0))`. A unit test on
a five-row fixture expected 30.0 and got 24.0.

**Decision.** DuckDB's `greatest()` skips NULLs, so an instalment with no recorded payment date
was scored as **0 days late** — i.e. counted as punctual — and pulled the mean down. The three
affected features now wrap the difference in
`CASE WHEN dpd IS NULL THEN NULL ELSE greatest(dpd, 0) END`, so unpaid instalments are excluded
from the mean instead of rewarded by it. `INST_MISSING_PAYMENT_COUNT` counts them separately.

**Consequences.** This is exactly the class of silent error that produced V0's unverifiable
numbers, and it was caught only because the expected values were computed by hand before the
code ran. Formula tests use hand-built fixtures with worked-out expectations, never values read
back from the implementation.

---

## ADR-018 — No class weighting; imbalance is handled at the threshold
**2026-08-19 · Accepted**

**Context.** V0 used `class_weight='balanced'` on every model. It inflated scores 4.9x
(mean 0.392 against an 8.07% event rate) and destroyed their interpretation as probabilities,
while the audit measured the ranking benefit as roughly +0.0007 AUC.

**Decision.** Every V2 candidate is fitted on the natural class balance. Imbalance is handled
where it belongs: at the decision threshold (Phase 11), after calibration (Phase 9).

**Consequences.** Calibration bias fell from **+0.311** to **−0.0003** without measurable loss
of discrimination, and the resulting threshold work became meaningful — a cost-optimal cut at
0.083 on a genuine probability, rather than 0.50 on an inflated score.

*Update 2026-10-05:* after the feature-policy retrain (ADR-029) the cost-optimal threshold is
**0.0970** (36.3% cheaper than 0.50); the 0.083 figure belongs to the earlier 233-input champion.

---

## ADR-019 — Champion selection uses a paired bootstrap, not overlapping CIs
**2026-08-19 · Accepted**

**Context.** The first selection rule called two models tied when their independent 95%
confidence intervals overlapped. On 46,127 validation rows each interval is about ±0.008 wide,
so a 0.014 AUC gap "overlapped" — and the rule selected logistic regression over XGBoost and
LightGBM, then broke the false tie on calibration.

**Decision.** A challenger is tied with the leader only when the bootstrap CI of the **paired**
AUC difference — both models resampled on identical rows — contains zero.

**Consequences.** Shared sampling noise cancels, and only LightGBM/XGBoost are genuinely tied
(difference +0.000947, CI [−0.0010, +0.0029]). The tie-break then went to calibration and
latency, which is what a tie-break is for. The wrong-model bug was caught by reading the
selection output, not by a test — a reminder that a rule can be implemented correctly and
still be the wrong rule.

---

## ADR-020 — Calibration is selected out-of-fold, and the answer was "none"
**2026-08-19 · Accepted**

**Context.** Isotonic regression fitted on validation reported an expected calibration error
of **0.000000** on that same validation split — and had the **worst** test log-loss of the
three methods (0.2427 vs 0.2376 uncalibrated). In-sample calibration metrics select the most
overfitting method, every time.

**Decision.** Method selection reads 5-fold cross-fitted scores. The final artefact is refitted
on all of validation, but nothing is *chosen* on a score the calibrator has already seen.

**Consequences.** The honest selection is `identity` — no calibrator. The champion, fitted
without class weighting (ADR-018), was already calibrated. Both validation columns are
published side by side in `reports/calibration/calibration_report.md` precisely so the reader
can see why the naive comparison would have shipped isotonic.

---

## ADR-021 — Fairness may reach REVIEW, never PASS
**2026-08-19 · Accepted**

**Context.** Five of six measured attributes trip the four-fifths screen. A validation layer
that could stamp `PASS` on fairness would eventually be asked to.

**Decision.** The `check_fairness` dimension is structurally incapable of returning `PASS`; its
best verdict is `REVIEW`, and the reasoning is written into the module docstring so a future
maintainer sees why before changing it.

**Consequences.** Fairness criteria are mutually incompatible when base rates differ — a model
cannot satisfy equalised odds and calibration simultaneously — so any single passing metric is
a choice of criterion, not a verdict. The platform publishes the measurements and withholds
the conclusion, because the conclusion needs data and legal context this project does not have.

---

## ADR-022 — The train/serve dtype guard
**2026-08-19 · Accepted**

**Context.** An end-to-end API test failed with "pandas dtypes must be int, float or bool" on
43 columns. Training data arrives from Parquet as float; a single-applicant JSON payload
arrives as a dict, and any column whose value is null becomes `object`. The same applicant
scored from a file and failed from the API.

A second, quieter case: `OrdinalEncoder` treats a Python `None` in an object column as a real
category but `np.nan` as missing, so a JSON `null` and a Parquet NaN encoded to *different*
codes — and the JSON one landed on the unknown code.

**Decision.** `NumericGuard` coerces the numeric branch to numeric (raising, with the column
named, when a value genuinely cannot be), and `NormaliseMissing` collapses every flavour of
missing to `np.nan` before encoding.

**Consequences.** Both were found by tests rather than in production, which is the entire
argument for having an end-to-end API suite that uses a real row rather than a hand-made
fixture.

---

## ADR-023 — The database stores platform lifecycle, not the dataset
**2026-08-19 · Accepted**

**Context.** Phase 18 asks for an operational database. The tempting move is to load the
Kaggle data into Postgres so the platform "has a database".

**Decision.** The schema holds nine tables covering what the platform *did*: model versions,
policy versions, prediction events, explanation events, human reviews, validation runs,
monitoring snapshots and system events. The training data is not copied into it.

Predictions store the applicant identifier and a **SHA-256 digest of the scored payload** —
never the payload. The digest proves what was scored without retaining an applicant's
financial record in an audit table.

**Consequences.** The audit trail is small, useful and defensible. Keeping a full copy of
every scored applicant because it is convenient is the habit that turns a demo into a breach.
SQLite is the default so the platform runs from a clone; `$DATABASE_URL` switches to the
Postgres in `docker-compose.yml` with no schema change.

---

## ADR-024 — An override without a reason is not a decision
**2026-08-19 · Accepted**

**Context.** Phase 19 requires a human-review workflow. The cheap version records a reviewer
and a new decision.

**Decision.** `human_reviews.reason` is NOT NULL in the schema, validated again in the
repository layer with a specific error, and again at the API with a ten-character minimum.
A review also captures the reviewer, the timestamp, the previous decision and whether the
change was an override.

**Consequences.** An audit trail that accepts "ok" as a justification is decoration. The
triple validation is deliberate: the schema constraint is the guarantee, the repository check
produces an error that names the real problem instead of surfacing a NOT NULL violation, and
the API check rejects before a transaction opens.

---

## ADR-025 — Two registries, because they answer different questions
**2026-08-19 · Accepted**

**Context.** V0's scorer loaded `best_model.joblib` by filename, which silently changes
meaning whenever anyone retrains.

**Decision.** MLflow answers *what did we try?* — every run, including the losers, with
parameters, metrics and tags. The operational database answers *what is serving right now?* —
exactly one champion, paired with its policy and feature-schema versions. The serving path
reads the second.

Promotion to champion retires the incumbent **in the same transaction**. Exactly one champion
is an invariant, not a convention: two champions means the serving path is ambiguous, and the
independent validator fails the registry dimension if it ever finds more than one.

**Consequences.** MLflow 3 refuses the filesystem store outright, so tracking uses a local
SQLite backend by default; `$MLFLOW_TRACKING_URI` points at a real server when there is one.
Both registries are optional at import time — the API starts and scores without either, it
simply reports that the audit trail is disabled rather than pretending to have one.

---

## ADR-026 — Tuning: the acceptance rule was fixed before the run, and the result is reported in full
**2026-08-19 · Accepted**

**Context.** V0 claimed hyperparameter optimisation as a delivered skill while its search
raised on all sixty fits.

**Decision.** An Optuna study scores each trial by cross-validation *inside the training
split*; the test split is never touched. An improvement counts only above a noise floor of
0.002 ROC-AUC, fixed before the run. The winner is then confirmed once on validation.

**Result, stated plainly.** Cross-validated AUC improved by **+0.0066** on the subsample the
study optimised over. Full-split validation AUC moved by **-0.000063** — nothing.
Reporting the cross-validated number alone would have overstated the result by two orders of
magnitude.

What the search *did* achieve is a fall in the train-validation gap from **0.0766**
to **0.0518**, by choosing heavier regularisation. That is a real improvement in the
dimension the independent validator flags, and not one in the dimension the objective was
measuring.

*Update 2026-10-05:* the study was re-run on the post-remediation champion (229 inputs, 25 trials,
60,000-row subsample). Cross-validated AUC improved by +0.0094, validation AUC moved by -0.0016
(inside the 0.002 noise floor), and the train-validation gap fell from 0.0794 to 0.0275. The
conclusion is unchanged: the champion was not swapped. The figures quoted above (0.0766 to
0.0518) belong to the earlier 233-input run.

**Consequences.** The champion is not swapped: on the selection metric the two models are
tied, and a tie is not a reason to change what is serving. The tuned artefact is kept as a
documented alternative. No report in this project claims a tuned model.

---

## ADR-027 — Counterfactuals vary only what an applicant could change
**2026-08-19 · Accepted**

**Context.** A counterfactual explorer that exposes every feature will be used to ask "what if
this applicant were younger?" — and the answer will be read as a recommendation.

**Decision.** Only four features are explorable: requested credit, annuity, goods price and
declared income. Age, gender, family status and all history features are excluded. Every
change recomputes the derived features that depend on it, because a model shown a higher
credit amount alongside an unchanged credit-to-income ratio is not being shown a person.

**Consequences.** Every output carries the same three-part label: not a causal effect, not
advice, not a guarantee. Probing a protected attribute is a legitimate *fairness* activity and
lives in the fairness report; mixing it into a counterfactual interface would invite exactly
the wrong reading.

---

## ADR-028 — The assistant refuses first, retrieves second, generates last
**2026-08-19 · Accepted**

**Context.** Phase 27 permits an LLM analyst. The failure modes are obvious: invented numbers,
implied lending decisions, and confident answers about things it has no evidence for.

**Decision.** Three ordered gates. **Refusal** happens before any retrieval — questions asking
for a lending decision, an applicant's personal data, or a forecast about a named individual
are rejected outright, and a refused question returns no facts as a consolation prize.
**Retrieval** is a deterministic keyword lookup against committed evidence files, returning
typed facts each carrying its source. **Generation** is last and optional: the model receives
only those facts, must cite them, and is instructed never to invent a figure or call the
output a probability of default.

**Consequences.** With no API key the assistant still answers, from the facts alone. That is
not a degraded mode: the facts and their sources *are* the answer, and the language model only
makes them read better. When retrieval finds nothing the answer is "unavailable" — there is no
fallback to general knowledge, and that behaviour is asserted in the test suite.

---

## ADR-029 — Demographic attributes are excluded from the model and kept for evaluation only
**2026-10-04 · Accepted**

**Context.** The first V2 champion used 233 inputs, including sex, age, date of birth and family
status. Earlier documentation only suppressed these attributes from reason *phrases*, which
reduces the harm of a stated rationale but does not make the model blind to them.

**Decision.** `configs/feature_policy.yaml` (version `feature-policy-v1`) excludes `CODE_GENDER`,
`DAYS_BIRTH`, `AGE_YEARS` and `NAME_FAMILY_STATUS` from fitting and serving. They remain available
in a separately built evaluation frame so subgroup diagnostics still work. Education, income and
regional population density are kept as *proxy-risk* fields and monitored. The champion was
retrained on the remaining 229 inputs.

**Consequences.** Test ROC-AUC moved from 0.7854 to **0.7807** (about −0.0047), the cost-optimal
threshold from 0.083 to **0.0970**, and reason-code coverage from 32.6% to 31.4%. The subgroup
screen still flags 5 of 6 attributes (age ratio 0.24), because correlated inputs remain. This is a
reduction in direct reliance, not a fairness control, and is documented as such in
`KNOWN_LIMITATIONS.md`.

---

## Pending decisions (to be recorded when taken)

| Topic | Phase | Options under consideration |
| --- | --- | --- |
| Imputation strategy (V2) | 4 | median+indicator vs model-based vs native LightGBM NaN handling |
| Champion selection rule | 6 | primary metric + non-overlapping bootstrap CI + calibration + latency |
| Calibration method | 9 | Platt vs isotonic on validation, selected on Brier/log-loss evidence |
| Demo threshold | 11 | expected-cost minimum under a documented, explicitly non-real cost matrix |
