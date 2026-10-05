# MASTER MISSION — REBUILD THIS CREDIT-RISK PROJECT INTO A SERIOUS END-TO-END PLATFORM

You are working inside an existing credit-risk / payment-difficulty machine-learning repository.

This is **not** a greenfield toy project.

An extensive forensic audit has already been performed on the existing repository. The current system is fundamentally an **offline notebook-based binary classification study** built on the Kaggle Home Credit Default Risk dataset.

Your job is **not to beautify the existing notebooks, not to merely improve the report, and not to bolt a dashboard onto the current architecture.**

Your mission is to transform the repository into a rigorous, reproducible, explainable, testable, deployable:

# Credit Risk Decision Intelligence Platform

The final system must cover:

- data engineering;
- relational feature engineering;
- leakage-safe preprocessing;
- model development;
- traditional scorecard challenger;
- champion/challenger comparison;
- hyperparameter optimisation;
- probability calibration;
- business decision simulation;
- threshold optimisation;
- explainability;
- fairness analysis;
- model validation;
- API serving;
- operational database;
- dashboard;
- testing;
- CI;
- experiment tracking;
- model registry;
- monitoring;
- drift simulation;
- governance artefacts;
- deployment;
- optional GenAI analytical assistant;
- final professional documentation.

Do not treat this as a Kaggle exercise.

Treat it as a serious **portfolio-grade credit-risk ML engineering system**.

---

# 0. FIRST RULE: INVESTIGATE BEFORE MODIFYING

Before changing anything:

1. Inspect the complete repository recursively.
2. Read all notebooks.
3. Read all Python modules.
4. Read README/documentation.
5. Inspect saved models and metadata.
6. Inspect processed datasets.
7. Inspect tests, if any.
8. Inspect configuration files.
9. Inspect the existing technical audit/report if available.
10. Inspect all generated audit evidence under `reports/`.
11. Determine what is:
   - original implementation;
   - audit-generated material;
   - dead code;
   - duplicated code;
   - working code;
   - broken code;
   - misleading documentation.

Do not assume that documentation is correct.

Runtime behaviour and reproducible evidence take priority.

The existing forensic audit should be treated as a strong starting point, but **independently verify important claims against the repository before relying on them**.

Do not destroy evidence from the legacy project.

---

# 1. KNOWN BASELINE THAT YOU MUST VERIFY

The audit currently indicates approximately the following state.

## Problem

Binary classification of Home Credit applicants for early payment difficulty.

The project is **not currently**:

- a traditional banking credit scorecard;
- a complete probability-of-default framework;
- a loan approval production system;
- an expected-loss engine;
- a deployed application.

## Dataset

Main original model uses essentially:

`application_train.csv`

with approximately:

- 307,511 rows;
- 122 raw columns;
- positive rate ≈ 8.07%.

The repository also contains relational/history tables such as:

- `bureau.csv`
- `bureau_balance.csv`
- `previous_application.csv`
- `POS_CASH_balance.csv`
- `credit_card_balance.csv`
- `installments_payments.csv`

which represent tens of millions of rows and were largely unused by the original modelling pipeline.

Verify all exact counts yourself.

## Existing models

The repository contains implementations/artifacts related to:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM
- CatBoost

The audit currently reports LightGBM test ROC-AUC around:

`0.7711`

Do not blindly copy this number.

Reproduce it.

## Known critical issue

The existing weighted LightGBM output appears badly calibrated.

Audit evidence suggests approximately:

- observed event/default-like rate ≈ 0.081;
- mean predicted score ≈ 0.392.

Therefore the current raw score must **not** automatically be called a calibrated Probability of Default.

## Other known weaknesses

Verify these:

- preprocessing implemented primarily inside notebooks;
- no reusable end-to-end inference pipeline;
- some preprocessing statistics not persisted;
- pre-split leakage in some transformations;
- unused SMOTE artefact;
- failed hyperparameter search;
- unreliable cross-validation artefact;
- threshold 0.50 selected without business justification;
- no real application;
- no API;
- no operational database;
- no production inference contract;
- no unit/integration/model tests in original project;
- no CI;
- no model registry;
- no real monitoring;
- incomplete fairness evaluation;
- multiple historical tables unused;
- dead or unused `src/` code;
- inconsistent dependency definitions.

Again:

**verify, do not merely assume.**

---

# 2. PRESERVE THE LEGACY SYSTEM

Do not rewrite history.

Create a clear distinction between:

```text
Legacy V0
```

and

```text
Modern Platform V2
```

The original notebooks, original artefacts and audit evidence must remain available.

Where appropriate create something such as:

```text
legacy/
reports/legacy_audit/
```

or preserve the existing tree and clearly document which artefacts belong to V0.

Do not silently overwrite the original saved models or historical results.

---

# 3. CREATE A PROJECT CONTROL SYSTEM BEFORE IMPLEMENTATION

Before major coding, create/update:

```text
PROJECT_MASTER_PLAN.md
IMPLEMENTATION_STATUS.md
DECISIONS.md
KNOWN_LIMITATIONS.md
VALIDATION_MATRIX.md
```

## PROJECT_MASTER_PLAN.md

Must contain:

- current architecture;
- target architecture;
- phases;
- dependencies;
- acceptance criteria;
- estimated effort;
- risks;
- exact deliverables;
- status.

## IMPLEMENTATION_STATUS.md

For every task use statuses:

```text
NOT_STARTED
IN_PROGRESS
IMPLEMENTED
TESTED
VERIFIED
BLOCKED
DEFERRED
```

Never mark something complete merely because code exists.

## DECISIONS.md

Record important design decisions such as:

- why DuckDB or another engine was selected;
- why particular imputation strategy was selected;
- why a model is champion;
- why a calibration technique was selected;
- why a threshold was selected;
- why some feature was rejected;
- why an external dependency was introduced.

## KNOWN_LIMITATIONS.md

Must remain brutally honest.

Examples:

- dataset target definition limitations;
- lack of true production data;
- inability to prove real-world fairness;
- inability to perform real production monitoring;
- limitations of available temporal information;
- absence of real LGD/EAD if applicable;
- simulated business economics;
- educational/demo status.

---

# 4. TARGET REPOSITORY ARCHITECTURE

Move toward a clean architecture similar to:

```text
credit-risk-platform/
│
├── data/
│   ├── raw/
│   ├── bronze/
│   ├── silver/
│   └── gold/
│
├── src/
│   └── credit_risk/
│       ├── config/
│       ├── data/
│       ├── validation/
│       ├── features/
│       ├── pipelines/
│       ├── models/
│       ├── tuning/
│       ├── calibration/
│       ├── scorecard/
│       ├── decisioning/
│       ├── explainability/
│       ├── fairness/
│       ├── monitoring/
│       ├── governance/
│       └── utils/
│
├── api/
│
├── app/
│
├── database/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── model/
│   └── e2e/
│
├── notebooks/
│   └── experiments/
│
├── configs/
│
├── scripts/
│
├── reports/
│   ├── figures/
│   ├── tables/
│   ├── validation/
│   ├── fairness/
│   └── monitoring/
│
├── model_cards/
│
├── validation_reports/
│
├── infra/
│
├── .github/
│   └── workflows/
│
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── README.md
└── Makefile
```

Adjust where technically justified.

Do not create folders merely for appearance.

Every important directory must have a real purpose.

---

# PHASE 1 — REPRODUCE AND FREEZE THE BASELINE

Goal:

Create a mathematically and computationally trusted V0 baseline.

Implement a reproducible command such as:

```bash
make reproduce-baseline
```

or:

```bash
python scripts/reproduce_baseline.py
```

It must:

1. identify exact original input data;
2. reproduce original preprocessing;
3. load or retrain the original selected model;
4. evaluate on the exact original hold-out set;
5. output all baseline metrics;
6. verify them against saved artefacts;
7. save a machine-readable baseline record.

Create:

```text
reports/baseline/baseline_metrics.json
reports/baseline/baseline_report.md
```

Include:

- ROC-AUC;
- PR-AUC;
- recall;
- precision;
- F1;
- balanced accuracy;
- Brier score;
- confusion matrix;
- class distribution;
- train/validation/test sizes.

Store hashes or equivalent provenance information for key artefacts.

## Acceptance criteria

The baseline must be reproducible from one documented command.

If an original result cannot be reproduced, explicitly document the discrepancy.

---

# PHASE 2 — DATA ENGINEERING REBUILD

The original project underuses the relational Home Credit dataset.

Build a real relational feature-engineering layer.

## 2.1 Data zones

Use:

```text
raw
bronze
silver
gold
```

### Raw

Original immutable Kaggle data.

Do not modify.

### Bronze

Type-cleaned and efficiently stored representation.

Prefer Parquet unless there is a strong reason not to.

### Silver

Applicant-level aggregates constructed from relational tables.

### Gold

Final model-ready applicant feature table.

---

# 2.2 Use the relational tables

Engineer meaningful applicant-level history features from available tables.

Examples include, where supported by the source data:

## Bureau

- number of bureau accounts;
- active account count;
- closed account count;
- bad debt indicators;
- total historical credit;
- outstanding debt;
- credit/debt ratios;
- overdue amount;
- maximum overdue amount;
- credit duration;
- account-type counts;
- recent account counts;
- bureau recency.

## Bureau balance

- DPD/status frequencies;
- recent delinquency;
- worst historical status;
- number of delinquent months;
- delinquency ratios;
- trend features where meaningful.

## Previous applications

- previous application count;
- approval count;
- rejection count;
- approval rate;
- rejection rate;
- previous requested amount;
- approved amount;
- requested/approved ratios;
- previous annuity statistics;
- contract-type history;
- product/channel features;
- recency-related values when valid.

## Instalments

- payment delay;
- days past due;
- early-payment behaviour;
- instalment amount vs payment amount;
- underpayment ratios;
- late-payment counts;
- maximum lateness;
- average lateness;
- payment consistency;
- number of instalments.

## Credit card

- balance;
- limit;
- utilisation;
- drawing behaviour;
- payment ratios;
- delinquency;
- active months;
- utilisation distribution.

## POS/CASH

- contract status;
- instalment history;
- delinquency;
- contract duration;
- behavioural aggregation.

Use multiple aggregation functions where meaningful:

```text
count
mean
median
min
max
std
sum
ratio
recent-window statistics
```

Do not generate thousands of meaningless features simply because it is possible.

---

# 2.3 Leakage protection

For **every feature**, determine:

> Would this information have been available at scoring/application time?

Create explicit documentation:

```text
reports/feature_availability_matrix.csv
```

Columns should include:

```text
feature_name
source_table
definition
aggregation
availability_time
potential_leakage
decision
reason
```

Any suspicious feature must be removed or clearly quarantined.

---

# 2.4 Efficient computation

The source tables are large.

Avoid loading everything unnecessarily into memory.

Consider:

- DuckDB;
- Parquet;
- chunking;
- pushdown;
- grouped SQL;
- cached applicant-level aggregate tables.

Benchmark memory/time.

Document architectural choice.

---

# PHASE 3 — DATA VALIDATION

Introduce real data contracts.

Validate:

- required columns;
- dtypes;
- allowed categories;
- ranges;
- uniqueness;
- primary keys;
- foreign-key-like relationships;
- missingness;
- impossible values;
- sentinel values;
- duplicated applicants;
- infinite values;
- feature schemas.

Add automated tests.

Examples:

```text
test_application_schema
test_target_binary
test_unique_sk_id_curr
test_no_gold_target_leakage
test_feature_order
test_no_inf_features
test_expected_feature_count
```

Do not rely on printed diagnostics.

Tests must fail when invariants fail.

---

# PHASE 4 — REUSABLE PREPROCESSING AND FEATURE PIPELINE

Remove production dependence on notebook cell order.

Build reusable fitted transformers / pipelines.

The complete inference path must be reproducible programmatically.

Example conceptual structure:

```text
Raw applicant data
        ↓
Schema validation
        ↓
Sentinel handling
        ↓
Missingness transformation
        ↓
Categorical handling
        ↓
Application-level feature engineering
        ↓
Historical aggregate join
        ↓
Feature alignment
        ↓
Estimator
```

Fit preprocessing statistics **only on training data**.

Do not calculate:

- medians;
- category mappings;
- encodings;
- scaling statistics;
- feature selection thresholds;

using validation or test data.

Persist the full pipeline.

A raw applicant dataset must be scoreable without manually reproducing notebook logic.

---

# PHASE 5 — DEFINE A VALID EXPERIMENTAL PROTOCOL

Create one canonical dataset split and evaluation protocol.

At minimum preserve:

```text
training
validation
held-out final test
```

If true chronological/out-of-time validation cannot be supported by the dataset:

**state that explicitly.**

Do not invent a fake production date split.

The final test set should remain untouched during model selection.

Create a configuration such as:

```yaml
random_seed: 42
target: TARGET
primary_metric: roc_auc
secondary_metrics:
  - pr_auc
  - brier
  - log_loss
  - ks
```

---

# PHASE 6 — CHAMPION / CHALLENGER MODELLING

Train and fairly compare at least:

1. Dummy baseline;
2. Logistic Regression;
3. traditional credit scorecard;
4. Random Forest;
5. XGBoost;
6. CatBoost;
7. LightGBM.

Use identical splits.

Build standard metric reporting.

For each model compute:

- ROC-AUC;
- PR-AUC;
- Brier score;
- log-loss;
- KS statistic;
- precision;
- recall;
- specificity;
- F1;
- balanced accuracy;
- confusion matrix;
- lift;
- gains;
- top-decile event rate;
- bootstrap confidence intervals where useful;
- training time;
- inference latency;
- model size.

Create comparison tables and plots programmatically.

Do not select a winner from a tiny metric difference without uncertainty analysis.

---

# PHASE 7 — HYPERPARAMETER OPTIMISATION

Repair the failed tuning workflow.

Prefer Optuna or another defensible framework.

Use:

- train/CV only;
- early stopping where appropriate;
- pruning;
- deterministic seeds;
- searchable but reasonable spaces;
- tracked trials.

Never tune on final test.

Persist:

```text
best_params
trial history
optimisation plots
study metadata
```

If tuning produces negligible improvement, report that honestly.

Do not force improvement.

---

# PHASE 8 — TRADITIONAL CREDIT SCORECARD

Create a genuine interpretable scorecard challenger.

Implement, as scientifically appropriate:

```text
Binning
→ WoE
→ IV
→ feature filtering
→ logistic regression
→ log odds
→ score scaling
```

Support concepts such as:

- base score;
- base odds;
- PDO where configured.

Document formulas mathematically.

For an applicant, output something like:

```text
Traditional Score: 684
Estimated risk: ...
Risk band: ...
```

Do not pretend that a scorecard is automatically superior.

Compare it fairly with ML models.

Create:

```text
reports/scorecard/
```

including:

- binning tables;
- WoE tables;
- IV table;
- coefficients;
- score mapping;
- validation metrics.

---

# PHASE 9 — PROBABILITY CALIBRATION

This phase is mandatory.

Raw weighted model scores must not automatically be called probability of default.

For top models compare:

- uncalibrated;
- sigmoid / Platt;
- isotonic.

Use validation/CV appropriately.

Evaluate:

- Brier score;
- log-loss;
- calibration curve;
- calibration slope/intercept if implemented;
- discrimination before and after calibration.

Calibration must never train on final test labels.

Choose calibration method based on evidence.

Persist a final model object that contains the calibrated inference path.

Create:

```text
reports/calibration/calibration_comparison.csv
reports/calibration/calibration_curves.png
```

Only after this step may the application call the model output a calibrated risk probability.

If calling it "Probability of Default" would overstate what the target means, use more precise language such as:

```text
Probability of payment difficulty
```

and document the target limitation.

---

# PHASE 10 — BUSINESS DECISION / POLICY ENGINE

Prediction and decision must be separate components.

The model outputs risk.

The policy engine applies a rule.

Architecture:

```text
Applicant
   ↓
Model
   ↓
Calibrated risk
   ↓
Decision policy
   ↓
Simulated action
```

Support configurable bands such as:

```text
LOW
MEDIUM
HIGH
VERY_HIGH
```

Potential simulated actions:

```text
ACCEPT
MANUAL_REVIEW
DECLINE
```

However:

**Do not claim these are real lending decisions.**

The dataset does not contain a real bank's complete underwriting policy.

Label them clearly as:

```text
simulated decision policy
```

---

# PHASE 11 — THRESHOLD AND COST LAB

Replace arbitrary threshold 0.50.

Build threshold analysis over `[0,1]`.

For each threshold calculate:

- TP;
- TN;
- FP;
- FN;
- TPR;
- FPR;
- precision;
- recall;
- approval/flag rate;
- event capture;
- expected simulated cost.

Cost parameters must be configurable.

Example:

```yaml
false_positive_cost: ...
false_negative_cost: ...
```

Never treat arbitrary example costs as real banking economics.

Create sensitivity analysis.

Visualise:

- expected cost vs threshold;
- approval rate vs threshold;
- recall vs threshold;
- precision vs threshold;
- default/event capture vs threshold.

Store the chosen demo threshold plus rationale.

---

# PHASE 12 — EXPLAINABILITY

Move explanation from notebook-only analysis into the actual platform.

Implement:

## Global

- SHAP summary;
- feature importance;
- dependence plots where useful;
- scorecard coefficients;
- permutation importance where appropriate;
- feature stability.

## Local applicant explanation

Return:

```text
predicted risk
risk band
main risk-increasing drivers
main risk-reducing drivers
```

Generate deterministic reason codes.

Example:

```text
Risk probability: 12.4%

Main risk drivers:
1. High credit-to-income ratio
2. Weak external risk score
3. Limited employment history

Risk reducers:
1. Lower repayment burden
2. Stable prior payment behaviour
```

Do not allow an LLM to invent these reasons.

Reason codes must originate from model/SHAP/scorecard outputs.

---

# PHASE 13 — COUNTERFACTUAL EXPLORER

Implement carefully if technically valid.

Allow exploration such as:

```text
Current simulated risk: 14.3%

Hypothetical:
credit amount decreases
repayment burden changes
```

Then recompute model prediction.

Clearly label:

```text
Counterfactual model scenario
Not a causal recommendation
Not financial advice
```

Never imply that changing one feature will causally change real-world default probability by the predicted amount.

---

# PHASE 14 — FAIRNESS AND SUBGROUP ANALYSIS

Fairness must become part of every model-validation run.

Where legally/ethically appropriate for this public dataset, evaluate model behaviour across relevant available groups.

Possible analysis variables include:

- sex/gender field;
- age groups;
- family status;
- education;
- income bands;
- region-related categories.

Metrics can include:

- group sample size;
- event rate;
- mean predicted risk;
- flag/rejection rate under the simulated policy;
- TPR;
- FPR;
- precision;
- calibration;
- Brier;
- ROC-AUC where sample size permits.

Do not make legal conclusions from these statistics alone.

Do not write:

```text
the model is fair
```

simply because one metric passes.

Create:

```text
reports/fairness/fairness_report.md
reports/fairness/subgroup_metrics.csv
```

Create automated fairness regression checks where sensible.

---

# PHASE 15 — MODEL GOVERNANCE ARTEFACTS

Generate:

```text
MODEL_CARD.md
DATA_CARD.md
INTENDED_USE.md
KNOWN_LIMITATIONS.md
MODEL_VALIDATION_REPORT.md
FAIRNESS_REPORT.md
```

Model card must contain:

- model version;
- owner;
- training data;
- features;
- target definition;
- intended use;
- prohibited use;
- metrics;
- calibration;
- threshold;
- limitations;
- fairness;
- explainability;
- test evidence;
- reproducibility command.

Do not claim regulatory compliance.

Use wording such as:

```text
governance-aware educational / portfolio prototype
```

where appropriate.

---

# PHASE 16 — INDEPENDENT MODEL VALIDATION LAYER

Create a validation workflow logically separated from model development.

Validation should independently evaluate:

```text
Data integrity
Reproducibility
Leakage
Discrimination
Calibration
Threshold/policy
Robustness
Subgroup performance
Explainability
Inference contract
Deployment tests
```

Produce a verdict matrix such as:

```text
Discrimination        PASS
Calibration           PASS
Reproducibility       PASS
Data Integrity        PASS
Fairness              REVIEW
Temporal Validation   NOT AVAILABLE
API Contract          PASS
Monitoring            SIMULATED
```

Final global status must be conservative.

For example:

```text
APPROVED FOR DEMONSTRATION
NOT APPROVED FOR REAL CREDIT DECISIONS
```

if that is what the evidence supports.

---

# PHASE 17 — FASTAPI SERVING LAYER

Build a proper backend independent of the dashboard.

Suggested endpoints:

```text
GET  /health
GET  /ready
GET  /model
GET  /model/metrics

POST /predict
POST /predict/batch
POST /explain
POST /policy/simulate

GET  /monitoring/summary
GET  /model-card
```

Use Pydantic validation.

Must reject:

- missing required fields;
- malformed types;
- unsupported values;
- impossible values;
- invalid payloads.

An invalid request must never silently become a valid score.

Return model metadata with predictions:

```json
{
  "risk_probability": 0.087,
  "risk_band": "MEDIUM",
  "simulated_decision": "MANUAL_REVIEW",
  "model_version": "...",
  "policy_version": "...",
  "explanation_id": "..."
}
```

Adjust exact schema based on implementation.

---

# PHASE 18 — OPERATIONAL DATABASE

Add PostgreSQL or another justified relational DB for application state.

Do not duplicate the entire Kaggle training dataset unnecessarily.

Operational database should focus on platform lifecycle.

Possible entities:

```text
model_versions
prediction_events
decision_events
explanation_events
human_reviews
policy_versions
validation_runs
monitoring_snapshots
system_events
```

For every prediction persist appropriate audit metadata such as:

- timestamp;
- prediction ID;
- model version;
- pipeline version;
- policy version;
- calibrated score;
- risk band;
- simulated decision;
- input schema version;
- explanation reference.

Never store unnecessary sensitive information merely because you can.

---

# PHASE 19 — HUMAN-IN-THE-LOOP REVIEW

Build a clear simulated manual-review workflow.

Example:

```text
Model risk
    ↓
Policy
    ↓
MANUAL_REVIEW
    ↓
Analyst review
    ↓
Confirm / Override
    ↓
Reason required
    ↓
Audit trail
```

Any override must capture:

- reviewer;
- timestamp;
- previous decision;
- new decision;
- reason.

For portfolio demo purposes this can use simulated users.

---

# PHASE 20 — APPLICATION / DASHBOARD

Only build this after the ML/API contracts exist.

Create a professional credit-risk application.

Streamlit is acceptable for speed if backend logic remains separated.

Avoid a notebook disguised as a dashboard.

## Required screens

### 1. Executive Overview

Show:

- total scored applicants;
- risk distribution;
- mean calibrated risk;
- risk bands;
- simulated decision distribution;
- model version;
- model health;
- recent alerts;
- validation status.

### 2. Applicant Scoring

Allow appropriate manual input and/or supported file input.

Return:

- calibrated risk;
- scorecard score;
- risk band;
- simulated policy result;
- explanation;
- model metadata.

### 3. Applicant 360

Show relevant application attributes and historical aggregates.

### 4. Explainability

Show:

- SHAP waterfall;
- reason codes;
- model drivers;
- scorecard explanation.

### 5. Portfolio Analytics

Show:

- risk distribution;
- event rate;
- lift;
- cumulative gains;
- deciles;
- model score distribution.

### 6. Threshold Lab

Interactive threshold.

When threshold changes, immediately recompute:

- simulated approvals/reviews/declines;
- false positives;
- false negatives;
- recall;
- precision;
- expected simulated cost.

### 7. Model Comparison

Compare champion/challengers.

### 8. Fairness Center

Subgroup evaluation.

### 9. Validation Center

Display:

- discrimination;
- calibration;
- robustness;
- test results;
- current validation verdict.

### 10. Monitoring

Display:

- data quality;
- feature drift;
- prediction drift;
- calibration/performance where labels exist;
- system health.

### 11. Model Registry

Show model versions and lifecycle.

### 12. Audit Trail

Show prediction/review/version events.

Do not fabricate live data.

Where real operational events do not exist, clearly label data as:

```text
demo
simulated
historical
```

---

# PHASE 21 — TESTING

The final project must have a real test suite.

At minimum cover:

## Data tests

- schema;
- target;
- keys;
- missingness expectations;
- forbidden leakage columns;
- relations.

## Feature tests

Test exact formulas for major engineered features.

## Pipeline tests

- fitting;
- transformation;
- serialization;
- reload parity;
- feature ordering;
- unknown categories.

## Model tests

- performance floor;
- deterministic fixture;
- score range;
- calibration;
- prediction regression.

## Scorecard tests

- WoE;
- score conversion;
- monotonicity where intended;
- reproducibility.

## Policy tests

- boundaries;
- risk bands;
- threshold changes;
- cost calculations.

## API tests

- valid prediction;
- invalid payload;
- batch scoring;
- model metadata;
- error handling.

## Database tests

- prediction logging;
- model version references;
- override logging.

## End-to-end tests

```text
raw applicant
→ validation
→ features
→ model
→ calibration
→ policy
→ explanation
→ API response
→ database audit record
```

No core component is "done" without automated tests.

---

# PHASE 22 — CI

Add GitHub Actions or equivalent.

At minimum:

```text
install
↓
lint
↓
type/static checks where configured
↓
unit tests
↓
integration tests
↓
model regression tests
↓
API tests
↓
build validation
```

Large training jobs do not have to execute on every push.

Separate lightweight CI from expensive model training.

---

# PHASE 23 — EXPERIMENT TRACKING AND MODEL REGISTRY

Integrate MLflow.

Every meaningful training run should log:

- parameters;
- metrics;
- dataset/version identifier;
- code version;
- feature set;
- seed;
- calibration;
- threshold;
- artefacts;
- plots;
- model.

Use clear lifecycle concepts:

```text
candidate
challenger
champion
retired
```

A production/demo scorer must load a registered/versioned model, not randomly locate `best_model.joblib`.

---

# PHASE 24 — DATA / ARTEFACT VERSIONING

Introduce sensible versioning.

DVC may be used if appropriate.

At minimum establish reproducible lineage:

```text
raw data version
→ feature dataset version
→ training run
→ model version
→ calibration version
→ policy version
→ prediction
```

A prediction should be traceable to the exact model and policy that produced it.

---

# PHASE 25 — MONITORING

Build a realistic monitoring framework.

Because this is not connected to a real lender, distinguish:

```text
real model evaluation on historical hold-out data
```

from:

```text
simulated operational monitoring
```

Monitor:

## Data quality

- missingness;
- schema violations;
- range violations;
- category changes.

## Feature drift

Use PSI and/or other suitable drift statistics.

## Score drift

Monitor calibrated risk distribution and risk bands.

## Performance

When labels are available:

- ROC-AUC;
- PR-AUC;
- Brier;
- calibration;
- recall/precision at policy threshold.

## Fairness

Track subgroup metrics over monitoring periods.

## Service health

- request volume;
- errors;
- latency;
- model version.

---

# PHASE 26 — CONTROLLED DRIFT SIMULATION

Since there is no real live stream, create controlled synthetic perturbations to demonstrate monitoring.

Examples:

- income distribution shift;
- credit amount shift;
- missingness increase;
- category frequency changes;
- external-score distribution shift.

Show that monitoring detects them.

Clearly label this:

```text
DRIFT SIMULATION
```

Never call it observed production drift.

---

# PHASE 27 — OPTIONAL GENAI CREDIT RISK ANALYST

Only begin this phase after the deterministic ML platform is stable.

The LLM must **not make lending decisions**.

Its role is explanation and analysis.

Possible capabilities:

```text
Why was applicant X classified as high risk?

Explain this SHAP result in plain language.

Compare the scorecard and LightGBM conclusions.

Summarise model validation findings.

What drift changed in the latest monitoring run?

Compare model version 1 and model version 2.

Explain why a validation gate failed.
```

The LLM must operate on structured retrieved evidence.

Do not allow hallucinated applicant facts.

Do not allow hallucinated model metrics.

Responses must cite internal structured sources or evidence where practical.

Implement guardrails.

If underlying information is unavailable, answer that it is unavailable.

---

# PHASE 28 — DOCKER AND DEPLOYMENT

Create:

```text
Dockerfile
docker-compose.yml
```

Target local stack may include:

```text
API
Dashboard
PostgreSQL
MLflow
```

Monitoring component if justified.

The entire platform should start with a documented command such as:

```bash
docker compose up --build
```

Add health checks.

Configuration and secrets must come from environment/configuration, never hard-coded credentials.

Provide `.env.example`, never commit real secrets.

---

# PHASE 29 — PERFORMANCE AND RESOURCE ENGINEERING

Measure:

- training time;
- feature-building time;
- memory usage;
- API latency;
- batch-scoring throughput;
- artefact sizes.

Do not optimise blindly.

Document major bottlenecks.

Large relational feature jobs should be cached where safe.

---

# PHASE 30 — SECURITY BASICS

Even as a portfolio application:

- validate all inputs;
- avoid arbitrary file execution;
- sanitise uploads;
- limit upload size;
- keep secrets outside repository;
- don't leak stack traces to users;
- use safe serialization practices;
- document limitations of pickle/joblib artefacts;
- do not log complete sensitive applicant payloads unnecessarily.

---

# PHASE 31 — FINAL MODEL COMPARISON

At completion produce a definitive comparison:

```text
Legacy LightGBM V0
Application-only clean baseline
Scorecard
XGBoost
CatBoost
LightGBM full relational
Calibrated champion
```

Show:

- data/features;
- ROC-AUC;
- PR-AUC;
- Brier;
- log-loss;
- KS;
- calibration;
- inference latency;
- interpretability;
- artefact size;
- suitability.

Do not manipulate the comparison to make the final system look better.

---

# PHASE 32 — BEFORE / AFTER ANALYSIS

Create a professional transformation summary.

Example:

```text
BEFORE

4 notebooks
Single application table
No reusable inference pipeline
Raw uncalibrated score
Default threshold 0.50
No API
No application
No database
No tests
No CI
No registry
No monitoring

↓

AFTER

Relational data pipeline
Versioned feature generation
Reusable scoring pipeline
Champion/challenger models
Traditional scorecard
Calibrated probabilities
Cost-sensitive policy simulation
Explainability
Fairness
FastAPI
Database + audit trail
Dashboard
Automated tests
CI
MLflow
Model registry
Monitoring
Docker deployment
Independent validation
```

Every "after" statement must correspond to something actually implemented and verified.

---

# PHASE 33 — FINAL REPORT

Do not simply expand the old 152-page audit.

Treat the existing audit as:

```text
PART A — Legacy System / Forensic Audit
```

Then produce a new modernisation report documenting what was actually built.

Potential major structure:

```text
1. Executive Summary

2. Original System
3. Audit Findings
4. Modernisation Objectives

5. Target Architecture
6. Data Architecture
7. Relational Data Engineering
8. Data Quality
9. Feature Engineering
10. Leakage Prevention

11. Experimental Design
12. Baseline
13. Scorecard
14. ML Models
15. Hyperparameter Optimisation
16. Champion Selection
17. Calibration
18. Threshold Analysis
19. Business Policy Simulation

20. Explainability
21. Fairness
22. Model Validation
23. Governance

24. Backend Architecture
25. API
26. Database
27. Dashboard
28. Human Review
29. Audit Trail

30. Testing
31. CI
32. Experiment Tracking
33. Model Registry
34. Monitoring
35. Drift Simulation
36. Deployment

37. GenAI Analyst
38. Security
39. Performance

40. Before vs After
41. Known Limitations
42. Future Work

Appendices
```

Use actual screenshots.

Use actual metrics.

Use actual diagrams.

Use actual terminal/test evidence.

Never create screenshots of components that do not exist.

Never write documentation describing functionality that was not implemented.

---

# PHASE 34 — README

README must allow a recruiter or engineer to understand the project quickly.

It should contain:

- what the system does;
- architecture diagram;
- screenshots;
- key metrics;
- setup;
- reproducibility;
- training;
- running API;
- running app;
- tests;
- Docker;
- limitations;
- directory structure.

Also provide:

```text
5-minute quickstart
```

---

# PHASE 35 — DEMO MODE

Create a safe deterministic demo mode.

The demo should allow someone to launch the platform without manual database preparation.

It should contain representative synthetic/demo applicants.

Never present synthetic applicants as real customers.

Provide a command such as:

```bash
make demo
```

if practical.

---

# DEFINITION OF DONE

This project is **NOT DONE** because:

- notebooks run;
- dashboard opens;
- AUC increased;
- report became longer;
- Dockerfile exists;
- MLflow package is installed.

The project is done only when the complete verified chain works:

```text
RAW DATA
   ↓
VALIDATED DATA
   ↓
RELATIONAL FEATURE ENGINEERING
   ↓
REPRODUCIBLE DATASET
   ↓
LEAKAGE-SAFE PIPELINE
   ↓
MODEL DEVELOPMENT
   ↓
CHAMPION / CHALLENGER VALIDATION
   ↓
CALIBRATION
   ↓
SIMULATED DECISION POLICY
   ↓
EXPLANATION
   ↓
FAIRNESS / VALIDATION
   ↓
VERSIONED MODEL
   ↓
FASTAPI
   ↓
APPLICATION
   ↓
DATABASE AUDIT TRAIL
   ↓
AUTOMATED TESTS
   ↓
CI
   ↓
MODEL REGISTRY
   ↓
MONITORING
   ↓
DEPLOYABLE DEMO
```

---

# VERY IMPORTANT SCIENTIFIC RULES

Never fabricate.

Never hide failed experiments.

Never silently alter train/test splits to improve metrics.

Never tune against the final test.

Never call an uncalibrated score "probability" without qualification.

Never call a simulated threshold a real bank underwriting rule.

Never call the project production-ready without evidence.

Never call the platform regulatory compliant.

Never invent temporal validation if the dataset does not support it.

Never invent screenshots.

Never invent test results.

Never invent monitoring history.

Never invent database activity.

Never invent model improvements.

Never claim a feature is leakage-free until checked.

Never remove the evidence of an unsuccessful experiment simply because it looks bad.

Scientific honesty is more important than making the project look perfect.

---

# ENGINEERING RULES

Prefer:

- modular code;
- type hints;
- configuration over magic constants;
- deterministic seeds;
- structured logging;
- reusable functions;
- small testable modules;
- explicit schemas;
- immutable raw data;
- automated tests;
- documented commands;
- one source of truth.

Avoid:

- giant scripts;
- notebook-only business logic;
- duplicated pipelines;
- duplicated feature definitions;
- hard-coded absolute paths;
- silent exception swallowing;
- hidden defaults;
- excessive abstraction;
- useless wrappers;
- architecture created only for visual complexity.

---

# WORKING METHOD

Do not attempt to write the entire platform in one uncontrolled pass.

For every phase:

## Step A — Inspect

Understand existing relevant code and artefacts.

## Step B — Plan

State:

- exact files to create;
- exact files to modify;
- architectural decision;
- risks;
- acceptance tests.

## Step C — Implement

Write the smallest coherent implementation that completes the phase.

## Step D — Test

Run:

- unit tests;
- relevant integration tests;
- data/model checks;
- smoke tests.

## Step E — Verify

Compare actual outputs against acceptance criteria.

## Step F — Document

Update:

```text
IMPLEMENTATION_STATUS.md
DECISIONS.md
KNOWN_LIMITATIONS.md
```

## Step G — Continue

Only then start the next phase.

---

# DO NOT ASK ME TO APPROVE EVERY SMALL CHANGE

You have autonomy for normal engineering choices.

Do not stop simply to ask:

- whether you may create a directory;
- whether you may install a reasonable package;
- whether you may refactor obviously dead code;
- whether you may add tests.

However, stop and clearly report before making an irreversible or scientifically consequential assumption when:

- required data is missing;
- target meaning cannot be established;
- a requested metric cannot be computed;
- a significant design choice would change the scientific interpretation;
- existing evidence contradicts the proposed architecture.

---

# CURRENT PRIORITY ORDER

Do the work in this order:

```text
P0
Legacy verification
Reproducibility
Critical scientific defects

P1
Data engineering
Relational features
Data validation
Reusable preprocessing

P2
Model benchmarking
Hyperparameter optimisation
Scorecard
Calibration

P3
Threshold / decision policy
Explainability
Fairness
Independent validation

P4
FastAPI
Database
Application
Audit trail

P5
Tests
CI
MLflow
Versioning
Monitoring
Drift simulations

P6
Deployment
Documentation
Demo

P7
Optional GenAI analyst
```

Do NOT prioritise the LLM or frontend before P0–P3 are scientifically solid.

---

# FIRST TASK — START NOW

Do **not** begin by coding random improvements.

Your first response/work cycle must:

1. recursively inspect the repository;
2. identify the actual current implementation;
3. compare it with the audit;
4. verify the major baseline claims;
5. identify all reusable vs dead components;
6. inspect every data source available;
7. inspect environment/dependencies;
8. inspect existing generated audit evidence;
9. create the target architecture;
10. create `PROJECT_MASTER_PLAN.md`;
11. create `IMPLEMENTATION_STATUS.md`;
12. create `DECISIONS.md`;
13. create/update `KNOWN_LIMITATIONS.md`;
14. define exact acceptance criteria for every phase.

Then give me a concise summary in this format:

```text
CURRENT VERIFIED STATE
======================

...

CRITICAL ISSUES
===============

...

LEGACY COMPONENTS TO KEEP
=========================

...

COMPONENTS TO REPLACE
=====================

...

TARGET ARCHITECTURE
===================

...

IMPLEMENTATION PHASES
=====================

P0 ...
P1 ...
...

FIRST IMPLEMENTATION TASK
=========================

...

FILES CREATED/MODIFIED
======================

...

COMMANDS RUN
============

...

VERIFICATION RESULTS
====================

...
```

After creating the plan and verifying the baseline, **continue directly into P0 implementation** unless a genuine blocker makes continuation scientifically unsafe.

The goal is not to create the largest amount of code.

The goal is to turn this repository into a project that an experienced Data Scientist, ML Engineer, credit-risk modeller, or technical interviewer can inspect and conclude:

> This person understands not only how to train a model, but how to engineer, validate, explain, govern, serve, monitor and defend an end-to-end machine-learning decision-support system.

Begin by investigating the repository.