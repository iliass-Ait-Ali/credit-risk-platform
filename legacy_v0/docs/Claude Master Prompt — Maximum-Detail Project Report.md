# MASTER TASK — REVERSE ENGINEER THE ENTIRE PROJECT AND WRITE THE MOST COMPLETE REPORT POSSIBLE

I have an old machine-learning/data-science project that I built several years ago, when AI and LLM tools were much weaker.

I no longer remember the project well.

I believe it may be related to **credit scoring, credit risk, loan default prediction, or something similar**, but this is only my memory.

**DO NOT assume that this description is correct.**

Your job is to first completely reverse engineer the repository, understand what the project really is, run and inspect everything that can reasonably be run, and then produce the **most comprehensive professional report possible**.

---

# 1. NO PAGE LIMIT

There is **NO fixed page target and NO maximum page limit**.

Do not aim for exactly 50 pages.

Do not stop simply because the report has become long.

Write **as much as the actual project justifies**.

If a complete treatment requires:

- 50 pages → write 50 pages.
- 80 pages → write 80 pages.
- 120 pages → write 120 pages.
- 200+ pages → write 200+ pages.

The objective is **completeness, technical depth, clarity, evidence, and professional quality**, not a specific page count.

However:

- Do not artificially inflate the report.
- Do not repeat the same information to increase length.
- Do not create useless filler.
- Do not use huge headings or excessive whitespace to increase page count.

Every additional page should contain useful information.

I want the report to capture **everything meaningful that can be learned from this repository**.

---

# 2. ABSOLUTE RULE — DO NOT TRUST MY MEMORY

My statement that this might be a credit-scoring project is only a clue.

Determine from the repository whether this is actually:

- Credit scoring
- Credit risk modelling
- Loan default prediction
- Probability of Default modelling
- Loan approval
- Fraud detection
- Customer risk classification
- Financial analytics
- Banking analytics
- Classification
- Regression
- Anomaly detection
- A dashboard
- An API
- A full application
- Or something else

Do not decide until you inspect the evidence.

The report should explicitly explain:

> What this project actually is and which repository evidence supports that conclusion.

---

# 3. GOLDEN RULE — NEVER INVENT ANYTHING

Never fabricate:

- Dataset names
- Dataset origins
- Numbers
- Number of observations
- Number of variables
- Performance metrics
- Accuracy
- ROC-AUC
- F1
- Precision
- Recall
- Confusion matrices
- Models
- Hyperparameters
- Features
- Screens
- APIs
- Tests
- Architecture
- Business requirements
- Results
- Conclusions
- Deployment status
- Database structure
- User roles

Every factual statement must be traceable to actual evidence from:

- Source code
- Notebooks
- Dataset files
- Configuration
- Documentation
- Model files
- Runtime execution
- Application screenshots
- Tests
- Logs
- Git history
- Saved plots
- Generated outputs

If something cannot be verified, clearly label it:

> **Not verifiable from available repository evidence.**

Also distinguish clearly between:

- implemented
- partially implemented
- experimental
- prototype
- mocked
- hard-coded
- unused
- legacy
- broken
- documented only
- runtime-tested
- validated
- production-ready

Never treat those labels as equivalent.

---

# 4. FIRST: PERFORM A COMPLETE REPOSITORY FORENSIC AUDIT

Before writing the report, inspect the whole repository.

Do not immediately start writing prose based on filenames.

Inspect:

- Every major directory
- Python source files
- Jupyter notebooks
- CSV files
- Excel files
- JSON
- Parquet
- SQL/database files
- Model artifacts
- Pickle/joblib files
- requirements.txt
- pyproject.toml
- environment.yml
- README files
- documentation
- Streamlit
- Flask
- FastAPI
- Django
- HTML/CSS/JavaScript
- frontend code
- templates
- assets
- dashboards
- plots
- tests
- scripts
- Docker
- deployment configuration
- CI/CD
- saved outputs
- configuration
- logs
- Git history where useful

Determine:

1. What the project does
2. What problem it solves
3. Who its intended user is
4. What data it uses
5. What its target variable is
6. What ML/statistical approach is used
7. How preprocessing works
8. How training works
9. How evaluation works
10. How inference works
11. Whether there is an application
12. Whether there is an API
13. Whether there is a dashboard
14. Whether there is a database
15. Whether there is deployment code
16. Which parts currently work
17. Which parts are obsolete or broken

---

# 5. EXECUTE THE PROJECT WHERE POSSIBLE

Do not rely only on static reading.

Attempt to reproduce the project.

Run where applicable:

- Environment installation
- Data preparation
- Notebooks
- EDA
- Feature engineering
- Training
- Evaluation
- Prediction
- Application
- API
- Dashboard
- Tests
- Validation scripts

Record the commands and results.

If old dependencies cause problems, make the smallest safe compatibility changes necessary.

Never silently modernize the original project.

For every compatibility modification, document:

- Original problem
- File affected
- Change made
- Why it was necessary
- Whether it changes model behaviour

Keep original logic intact whenever possible.

---

# 6. TAKE REAL SCREENSHOTS

If the project has a user interface, dashboard, web application, notebook output, API documentation, visualization interface, or other meaningful visual component:

**Run it and capture real screenshots.**

Do not use fake/mock screenshots unless the repository itself uses a documented mock environment.

Capture screenshots of every meaningful screen or state.

For each screenshot include a professional caption explaining:

- What page is shown
- What the user is seeing
- What information is important
- What action can be performed
- Why this screenshot matters

Screenshots should be high quality and readable.

If useful, include annotated screenshots with numbered callouts.

---

# 7. CREATE PROFESSIONAL DIAGRAMS

Do not rely on ASCII diagrams in the final report.

Create proper diagrams using Mermaid, Graphviz, PlantUML, SVG, Python, or another reproducible method.

Generate every diagram that helps explain the project.

Potential diagrams include:

- System context
- Overall architecture
- Repository structure
- Data pipeline
- ML pipeline
- Training pipeline
- Prediction pipeline
- Feature engineering workflow
- Model comparison workflow
- Application architecture
- Backend architecture
- Frontend architecture
- API flow
- Database/data model
- User workflow
- Authentication workflow
- Deployment architecture
- Testing architecture
- Model lifecycle
- Credit decision process
- Explainability pipeline
- Data preprocessing pipeline

Only create diagrams applicable to the actual repository.

Save diagram source files so they are reproducible.

---

# 8. REPORT STRUCTURE

Determine the optimal final Table of Contents after understanding the repository.

Do not force the project into a generic template if the actual architecture suggests a better structure.

At minimum investigate whether the report should contain the following chapters.

## Part I — Executive and Project Context

### 1. Executive Summary
Explain the entire project in several pages if necessary.

Include:

- Problem
- Solution
- Data
- ML approach
- Application
- Results
- Technical architecture
- Major strengths
- Major limitations
- Current state

### 2. Project Background

Explain:

- Domain
- Original motivation
- Business context
- Problem importance
- Intended users
- Expected decision supported by the model

### 3. Project Objectives

Recover objectives from code/docs where possible.

Distinguish:

- Original objectives
- Objectives inferred from implementation
- Objectives proposed during current analysis

Never confuse them.

---

# Part II — Reverse Engineering Findings

### 4. Repository Analysis

Explain:

- Folder structure
- Components
- Technologies
- Entry points
- Dependencies
- Important files
- Dead/legacy code if present

Include a repository architecture diagram.

### 5. What the Project Actually Does

Provide a definitive technical classification.

For example, if appropriate, distinguish between:

- Credit scoring
- Probability of Default
- Default classification
- Loan approval
- Risk segmentation

Explain why.

---

# Part III — Data

### 6. Dataset Origin

Investigate the source.

If the dataset appears public, identify clues from:

- Column names
- Documentation
- filenames
- metadata
- URLs
- notebooks

Do not state the source as certain unless verified.

### 7. Data Dictionary

Create a comprehensive data dictionary.

For every variable document:

| Variable | Type | Meaning | Unit | Missing | Role | Transformation |
|---|---|---|---|---|---|---|

Explain every feature possible.

### 8. Dataset Statistics

Calculate actual:

- Rows
- Columns
- Duplicates
- Missingness
- Target distribution
- Numeric distributions
- Categories
- Outliers
- Correlations

Generate new professional figures where they improve understanding.

### 9. Data Quality

Analyze:

- Missing values
- Duplicates
- invalid values
- inconsistent categories
- class imbalance
- suspicious fields
- leakage risks
- identifiers
- temporal issues
- outliers

### 10. Exploratory Data Analysis

Go much deeper than simply reproducing existing notebook plots.

Investigate:

- Target distribution
- Feature distributions
- Relationships with target
- Correlations
- Categorical effects
- Risk patterns
- Potential interactions
- Outliers

Clearly distinguish **new analysis performed for documentation** from the **original project's analysis**.

---

# Part IV — Data Preparation and Feature Engineering

Document every preprocessing step in execution order.

Examples, only if actually present:

- Missing-value imputation
- Outlier handling
- Encoding
- One-hot encoding
- Ordinal encoding
- Scaling
- Normalization
- Feature selection
- PCA
- Binning
- Weight of Evidence
- Information Value
- Derived ratios
- Class balancing
- SMOTE
- Sampling
- Train/test split

For each transformation explain:

1. What was done
2. Why it was done
3. Exact implementation
4. Input
5. Output
6. Parameters
7. Potential problems
8. Leakage considerations

Create a preprocessing flow diagram.

---

# Part V — Machine Learning / Statistical Modelling

### Problem formulation

Explain mathematically.

For classification:

\[
f(X) \rightarrow \hat{y}
\]

If probabilities are generated:

\[
P(Y=1 \mid X)
\]

Explain what 0 and 1 represent from repository evidence.

---

# 11. MODELS

Document EVERY actual model.

Potential examples:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost
- SVM
- KNN
- Neural Network
- Credit scorecard

But never include a model simply because it is common.

For every implemented model explain:

### Theory

Explain the algorithm enough that a technical reader understands it.

### Why it may have been used

Distinguish actual documented reasoning from your interpretation.

### Implementation

Reference exact files/functions/notebooks.

### Hyperparameters

Extract actual values.

### Training

Explain exactly how it was trained.

### Advantages

In the context of this project.

### Limitations

In the context of this project.

---

# 12. MODEL TRAINING PIPELINE

Explain the exact sequence:

Raw data  
→ cleaning  
→ preprocessing  
→ splitting  
→ feature engineering  
→ training  
→ prediction  
→ evaluation  
→ persistence

Create a full training architecture diagram.

Discuss reproducibility and random seeds.

---

# 13. MODEL EVALUATION

Recalculate results where possible.

Document actual:

- Accuracy
- Balanced accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- PR-AUC
- Specificity
- Sensitivity
- Log loss
- Confusion matrix

Only include metrics relevant to the actual task.

Generate clean figures:

- Confusion matrix
- ROC curve
- Precision-recall curve
- Model comparison
- Calibration curve
- Feature importance

Do not manually enter fake numbers.

---

# 14. CREDIT-RISK-SPECIFIC ANALYSIS IF APPLICABLE

If this is genuinely a credit-risk project, examine:

- Probability of Default
- Risk ranking
- Good/bad borrower definition
- Default horizon
- Score calibration
- Cut-off threshold
- Approval/rejection decision
- False-positive cost
- False-negative cost
- Risk bands
- Expected loss where relevant
- Business interpretation

Explain that:

\[
Expected\ Loss = PD \times LGD \times EAD
\]

only if PD/LGD/EAD concepts are materially relevant.

Do NOT imply that the application implements expected loss unless it actually does.

---

# 15. CREDIT SCORECARD IF PRESENT

If the project uses:

- WoE
- IV
- Logistic Regression
- Score scaling
- Points to Double Odds
- Base score
- Odds

explain the complete methodology mathematically.

Potential standard relation:

\[
Score = Offset + Factor \cdot \ln(Odds)
\]

with:

\[
Factor = \frac{PDO}{\ln(2)}
\]

but only connect this formula to the implementation if applicable.

Explain exactly how the project's final score is generated.

---

# 16. MODEL INTERPRETABILITY

Investigate whether the original project uses:

- Feature importance
- Coefficients
- SHAP
- LIME
- Partial dependence
- Scorecard points
- Decision tree rules

Document existing interpretability.

Then, if useful, create a separate section:

> Additional interpretability analysis performed during report reconstruction.

Do not pretend modern analyses were part of the original project.

---

# Part VI — Software / Application

If an application exists, document **every page individually**.

For every screen:

## Page Name

### Purpose
### Intended user
### Screenshot
### UI components
### Inputs
### Outputs
### User actions
### Data source
### Model interaction
### Backend interaction
### Validation
### Error states
### Implementation files
### Known limitations

Do not skip "simple" pages.

---

# 17. APPLICATION ARCHITECTURE

If applicable, explain:

- UI
- backend
- ML model
- database
- serialization
- request processing
- preprocessing
- prediction
- response
- visualization

Create an end-to-end architecture diagram.

Example conceptual process:

User  
→ Input Form  
→ Validation  
→ Preprocessing  
→ ML Model  
→ Probability  
→ Decision/Score  
→ UI Result

Use the real implementation.

---

# 18. API

If API endpoints exist, inventory every endpoint.

Create:

| Method | Route | Purpose | Input | Output | Auth | Implementation |
|---|---|---|---|---|---|---|

For important routes explain the entire execution chain.

---

# 19. DATABASE

If a database exists:

- Identify technology
- Tables/collections
- Fields
- Relationships
- Keys
- Lifecycle
- Persistence strategy

Create an ER/data-model diagram.

---

# Part VII — Testing and Validation

Investigate all existing tests.

Document:

- Unit tests
- Integration tests
- Model tests
- Data tests
- UI tests
- API tests
- End-to-end tests

Actually execute them where possible.

Report actual:

- Passed
- Failed
- Skipped
- Broken

Never claim testing coverage simply because a tests folder exists.

Also assess what important tests are missing.

---

# Part VIII — Security, Ethics and Responsible Credit ML

If this concerns lending/credit decisions, include a serious dedicated chapter.

Investigate whether data includes variables such as:

- Gender
- Age
- Marital status
- Nationality
- Geography
- Employment
- Other potentially sensitive/proxy attributes

Discuss carefully:

- Bias
- Fairness
- Explainability
- Disparate impact
- Privacy
- Data protection
- Model governance
- Human oversight
- Adverse-action explanation
- Drift
- Regulatory risk

Do not accuse the project of discrimination without evidence.

Explain **risks and evaluation requirements**.

---

# Part IX — Reproducibility

Document exactly how another engineer could reproduce the project.

Include:

1. Requirements
2. Environment setup
3. Data location
4. Dependency installation
5. Training
6. Evaluation
7. Application startup
8. Tests
9. Expected outputs

Include exact commands verified during your work.

---

# Part X — Technical Audit

Perform a professional audit.

Assess:

- Code organization
- Maintainability
- Modularity
- Naming
- Documentation
- Data leakage
- ML methodology
- Metric choice
- Reproducibility
- Testing
- Error handling
- Dependency management
- Security
- Scalability
- Deployment
- Monitoring
- Model governance

For every issue use:

### Finding
### Evidence
### Severity
### Consequence
### Recommended improvement

Use severity labels such as:

- Critical
- High
- Medium
- Low

only where justified.

---

# Part XI — Original Project vs Modern 2026 Standards

This is important because the project is old.

Create a chapter explaining:

## What was reasonable when the project was originally built?

Then:

## What would we do differently today?

Potential improvements include, only where relevant:

- Better train/validation/test design
- Cross-validation
- Hyperparameter optimization
- Better calibration
- SHAP
- Fairness analysis
- MLflow
- DVC
- Feature stores
- FastAPI
- Docker
- CI/CD
- Automated testing
- Monitoring
- Drift detection
- Model registry
- Modern dashboard
- Cloud deployment
- LLM explanation layer
- RAG documentation assistant

Important:

**Do not rewrite history.**

Clearly separate:

> ORIGINAL PROJECT

from:

> MODERNIZATION RECOMMENDATION

---

# Part XII — Current Limitations

Create a brutally precise limitation register.

For each limitation:

| ID | Limitation | Evidence | Impact | Severity | Recommendation |
|---|---|---|---|---|---|

Include technical and ML limitations.

---

# Part XIII — Future Roadmap

Create a realistic modernization roadmap.

Potential phases:

### Phase 1 — Reproducibility
### Phase 2 — Data-quality hardening
### Phase 3 — ML redesign
### Phase 4 — Explainability/fairness
### Phase 5 — API/application modernization
### Phase 6 — MLOps
### Phase 7 — Cloud deployment
### Phase 8 — Monitoring
### Phase 9 — Optional GenAI capabilities

For every phase state:

- Objective
- Tasks
- Deliverables
- Dependencies
- Acceptance criteria

---

# Part XIV — FINAL UNDERSTANDING OF THE PROJECT

Include a chapter written so that I can study it before presenting the project to someone.

Explain:

> "If you had to explain this entire project to your supervisor in 10 minutes, this is what you need to understand."

Then provide deeper subsections explaining the most important pieces I should be able to defend technically.

Include likely supervisor/interviewer questions such as:

- Why this problem?
- Why this dataset?
- Why this target?
- Why these features?
- Why this model?
- Why this metric?
- What is data leakage?
- How did you prevent overfitting?
- Why isn't accuracy enough?
- What would happen in production?
- What are the ethical concerns?
- What would you improve today?

Provide answers grounded in the actual project.

---

# Part XV — APPENDICES

Use appendices extensively rather than omitting technical information.

Potential appendices:

### Appendix A — Repository tree

### Appendix B — Complete dataset dictionary

### Appendix C — Model hyperparameters

### Appendix D — API endpoint inventory

### Appendix E — Test inventory

### Appendix F — Environment/dependencies

### Appendix G — Reproduction commands

### Appendix H — Additional plots

### Appendix I — Mathematical reference

### Appendix J — Screenshot catalogue

### Appendix K — Architecture diagrams

### Appendix L — Glossary

### Appendix M — Acronyms

### Appendix N — Known issues

### Appendix O — File-by-file technical inventory

Add further appendices whenever useful.

---

# 20. REPORT VISUAL QUALITY

The final document must look like a professional engineering/data-science report.

Use:

- Consistent heading hierarchy
- Table of contents
- Page numbers
- Figure numbering
- Table numbering
- Cross-references
- Captions
- Consistent typography
- Professional tables
- Code formatting
- Equations
- Section breaks
- Headers/footers
- Landscape pages where wide diagrams/tables require them

Avoid:

- Ugly ASCII diagrams
- Screenshots stretched beyond readability
- Giant empty spaces
- Repeated text
- AI-style filler
- Fake quotations
- Unsupported marketing language

---

# 21. SCREENSHOTS AND FIGURES MUST BE REFERENCED IN TEXT

Never drop images into the report without explaining them.

Before or after each major figure discuss what it demonstrates.

Example:

> Figure X shows the final prediction interface. The user provides the borrower attributes required by the preprocessing pipeline. After validation, the same transformation sequence used during model training is applied before the serialized classifier produces the prediction.

Use the actual behaviour.

---

# 22. SOURCE-CODE TRACEABILITY

Whenever explaining an important technical behaviour, reference its implementation.

Example format:

> The preprocessing logic is implemented in `src/preprocessing.py`, primarily through `prepare_features()`.

Do this for:

- preprocessing
- training
- predictions
- metrics
- UI
- API
- database
- model loading
- calculations

Do not fill every sentence with filenames, but make the document sufficiently traceable for another developer.

---

# 23. PRESERVE ORIGINAL PROJECT + CREATE REPORT ARTIFACTS SEPARATELY

Do not destructively modify the original repository.

Put generated material under a dedicated structure such as:

```text
reports/
├── FINAL_PROJECT_REPORT.docx
├── FINAL_PROJECT_REPORT.pdf
├── evidence/
├── screenshots/
├── diagrams/
├── figures/
├── tables/
├── logs/
└── report_sources/
```

If compatibility patches are necessary, preserve them clearly and document them.

---

# 24. OUTPUT FORMAT

The primary deliverables should be:

```text
reports/FINAL_PROJECT_REPORT.docx
reports/FINAL_PROJECT_REPORT.pdf
```

Also preserve:

```text
reports/screenshots/
reports/diagrams/
reports/figures/
reports/evidence/
```

The DOCX and PDF must contain the actual embedded screenshots, diagrams, tables, equations and figures.

Do not give me only Markdown unless there is a technical reason the DOCX/PDF cannot be generated.

---

# 25. QUALITY CONTROL BEFORE FINISHING

Before declaring completion, verify mechanically where possible:

## Content

- No empty placeholder sections
- No TODOs unintentionally left
- No invented metrics
- No invented project facts
- No broken figure references
- No missing major component
- No obviously duplicated sections

## Figures

- Every image exists
- Every screenshot is readable
- Every figure has a caption
- Architecture diagrams are readable
- No text overlaps

## Tables

- Tables fit pages
- Headers repeat where useful
- Values are readable
- No columns are cut off

## Document

- Table of contents works
- Page numbering works
- Heading levels are consistent
- Figure numbering works
- Table numbering works
- Cross-references work where possible

## PDF

Render the final PDF and visually inspect it page by page.

Look specifically for:

- clipping
- blank pages
- broken diagrams
- unreadable screenshots
- overflowing tables
- orphaned headings
- bad page breaks
- corrupted symbols/equations

Fix these problems before considering the report final.

---

# 26. DO NOT SUMMARIZE WHEN DETAIL IS AVAILABLE

This is a critical instruction.

If an important component deserves 10 pages, do not compress it into 2 pages merely to keep the report short.

For example, if the project contains several models, do not write:

> "Several machine-learning models were compared and Random Forest performed best."

Instead explain:

- Every model
- How it works
- How it was configured
- Why it was used
- Training results
- Validation results
- Comparison
- Statistical/business meaning
- Limitations
- Final selection logic

The same principle applies to:

- Data
- Architecture
- UI
- preprocessing
- model evaluation
- testing
- deployment
- business logic

---

# 27. USE DEPTH, NOT REPETITION

I want **maximum useful detail**.

That means:

BAD:

> Random Forest is a machine-learning algorithm. Random Forest uses many trees. Random Forest is powerful. Random Forest was used in the project.

GOOD:

Explain:

- Bootstrap sampling
- Tree construction
- Feature subsampling
- Aggregation
- Bias/variance implications
- Hyperparameters
- Class imbalance behaviour
- Probability estimates
- Feature importance limitations
- Exact project implementation
- Results
- Why it compares differently with logistic regression
- Applicability to credit risk

Use this level of depth throughout the report.

---

# 28. INVESTIGATE THINGS I MAY HAVE FORGOTTEN

Because I no longer remember this project well, actively search for interesting or important components that I have not mentioned.

Examples:

- Hidden notebooks
- Alternative models
- Abandoned experiments
- Feature-selection logic
- Cached model files
- Old dashboards
- Extra datasets
- Evaluation scripts
- Visualization scripts
- Business rules
- Threshold logic
- Saved predictions
- Unused files
- Alternative branches visible in Git history

Do not assume that the obvious entry point represents the entire project.

---

# 29. DOCUMENT CONTRADICTIONS

If README documentation says one thing but code does something else, document the discrepancy.

Example:

> Documentation states X, while runtime implementation performs Y.

Determine which source is authoritative based on actual execution.

Do not silently choose one.

---

# 30. RECONSTRUCT THE HISTORY WHEN POSSIBLE

Use Git history, file timestamps, old notebooks or documentation where useful to understand how the project evolved.

Create a project evolution section if sufficient evidence exists.

Distinguish evidence from speculation.

---

# 31. MAKE THE REPORT SELF-CONTAINED

A reader should NOT need the repository open beside them to understand the project.

Explain technical concepts when necessary.

For example, if ROC-AUC is important, explain:

- ROC curve
- True positive rate
- False positive rate
- AUC interpretation
- Why it matters
- Limitations
- What the project's result means

Do this without turning the report into a generic ML textbook.

Tie theory directly to the project.

---

# 32. FINAL STANDARD

Imagine that this report will be reviewed by:

- A university professor
- A senior data scientist
- A machine-learning engineer
- A bank risk specialist
- A software architect
- A recruiter
- My internship supervisor

They should each be able to find sufficient evidence and depth for their perspective.

The final document should demonstrate not merely:

> "Here is some code that trains a model."

It should demonstrate:

> the full problem → data → reasoning → engineering → modelling → validation → software → limitations → modernization story.

---

# 33. MOST IMPORTANT FINAL INSTRUCTION

**Do not stop because the document feels long.**

Continue until every meaningful part of the repository has been documented at an appropriate level of detail.

The size of the repository and the amount of evidence should determine the report length.

Before stopping, ask yourself:

> "Is there any important file, algorithm, model, dataset, screen, workflow, result, architectural component, test, limitation, assumption, or technical decision that a serious reader would still need explained?"

If yes, continue documenting.

The final report should be **as complete as reasonably possible from the evidence available in the project**.