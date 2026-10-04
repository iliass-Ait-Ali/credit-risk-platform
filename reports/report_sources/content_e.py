# -*- coding: utf-8 -*-
"""Report content, part E: Parts VII–XI (credit risk, interpretability, software, testing, ethics)."""

BLOCKS = [
    '## 27. Statistical comparison of the models',

    '### 27.1 What the project did',

    'Notebook 03 draws 500 bootstrap resamples of the validation set per model and reports a 95% '
    'percentile interval for each AUC. The method is sound. The results are saved as '
    '`auc_confidence_intervals.csv` and reproduce exactly.',

    '### 27.2 New analysis: the same test on the held-out partition',

    'The audit repeated the exercise with 1,000 replicates on the **test** set, which is the partition '
    'that matters for a final claim.',

    '[TBL reports/tables/test_auc_bootstrap_ci.csv | **New analysis.** Test-set ROC-AUC with 1,000-'
    'replicate bootstrap 95% confidence intervals for all six models. | 6 | auc,mean,lo,hi]',

    '| Model | Test AUC | 95% CI | Width |',
    '| --- | --- | --- | --- |',
    '| LightGBM | 0.7711 | [0.7636, 0.7786] | 0.0150 |',
    '| XGBoost | 0.7696 | [0.7613, 0.7769] | 0.0156 |',
    '| CatBoost | 0.7668 | [0.7594, 0.7744] | 0.0150 |',
    '| Logistic Regression | 0.7506 | [0.7426, 0.7589] | 0.0163 |',
    '| Random Forest | 0.7494 | [0.7419, 0.7568] | 0.0149 |',
    '| Decision Tree | 0.7108 | [0.7014, 0.7204] | 0.0190 |',

    '### 27.3 What can and cannot be concluded',

    '| Comparison | Difference | Verdict |',
    '| --- | --- | --- |',
    '| LightGBM vs XGBoost | 0.0015 | **not distinguishable** — intervals overlap almost completely |',
    '| LightGBM vs CatBoost | 0.0043 | **not distinguishable** — substantial overlap |',
    '| Best booster vs Logistic Regression | 0.0205 | **distinguishable** — intervals are disjoint |',
    '| Logistic Regression vs Random Forest | 0.0012 | **not distinguishable** |',
    '| Any model vs Decision Tree | ≥ 0.039 | **distinguishable** |',

    '> The defensible statement is: **"gradient boosting beats a linear baseline by about 0.02 AUC; the '
    'three boosting libraries are indistinguishable from one another on this data."** The project\'s '
    'framing — "LightGBM is the best model" — overstates what 46,127 test rows can establish. Its own '
    'notebook says as much and is not heeded.',

    '**A methodological caveat the audit applies to its own numbers.** Percentile bootstrap intervals on '
    'the same resample for two models are not independent, so comparing them by eye is conservative but '
    'not exact. The correct test is a paired one — DeLong\'s test, or a bootstrap of the *difference* — '
    'and neither the project nor this audit ran it. The conclusion would not change: a paired test on a '
    '0.0015 difference with this sample size cannot reach significance.',

    '[PB]',

    '# Part VII — Credit-Risk-Specific Analysis',

    '## 28. Reading the model as a credit-risk practitioner would',

    'This chapter applies the standard credit-risk lens. Every quantity in it is **new analysis for this '
    'report** — the project computed none of them.',

    '### 28.1 The good/bad definition',

    '| Question | Answer from the repository |',
    '| --- | --- | ',
    '| What is a "bad"? | A client with payment difficulty: late by more than X days on at least one of '
    'the first Y instalments |',
    '| What are X and Y? | **Not disclosed** in the Kaggle documentation. The model therefore targets a '
    'definition it cannot state |',
    '| What is a "good"? | "All other cases" — including indeterminates and possibly not-yet-matured loans |',
    '| Are indeterminates excluded? | **No.** There is no exclusion or indeterminate band |',
    '| What is the performance window? | The "first Y instalments", so early-life delinquency |',
    '| Is there an out-of-time validation? | **No.** No date column exists (§12.4) |',

    '! In a regulated model-development standard, three of those six rows would block approval on their '
    'own. This is not a criticism of the project — the information genuinely is not in the dataset — but '
    'it is a hard ceiling on what the work can claim.',

    '### 28.2 Discriminatory power in industry terms',

    '| Statistic | Value | Interpretation |',
    '| --- | --- | --- |',
    '| ROC-AUC | **0.7711** | |',
    '| **Gini** = 2·AUC − 1 | **0.5422** | typical of an application-only consumer scorecard |',
    '| **Kolmogorov–Smirnov** | **0.4075** | the maximum separation between the cumulative score '
    'distributions of goods and bads. Above 0.40 is generally considered acceptable for application '
    'scoring |',
    '| PR-AUC | 0.2531 | 3.14× the 0.0807 no-skill baseline |',
    '| Divergence of the score deciles | 3.47× lift in the top decile, 0.09× in the bottom | see below |',

    '> **Benchmark, stated as context rather than as a claim about this project.** Published work on this '
    'competition using the application table alone typically lands in the 0.75–0.78 AUC range; adding '
    'aggregates from the bureau and instalment tables typically moves it to 0.79–0.80. **0.7711 is at the '
    'strong end of what a single-table model achieves on this data**, which is a genuine credit to the '
    'feature engineering — and it also means the 0.02–0.03 the project left on the table is sitting in '
    'the seven tables it never opened.',

    '### 28.3 Risk banding and gains',

    '[TBL reports/tables/risk_deciles_lightgbm_test.csv | **New analysis.** The test population sorted by '
    'score into ten equal bands, riskiest first, with observed default rate, lift and cumulative capture. | '
    '10 | n,bads,mean_p,min_p,max_p,bad_rate,cum_pct_bads,cum_pct_pop,lift]',

    '[FIG reports/figures_new/F11_gains_lift.png | **New analysis.** Left: observed default rate by score '
    'decile, with the lift over the portfolio average. Right: the cumulative gains curve — the share of '
    'all defaults captured as a function of the share of the portfolio reviewed worst-first.]',

    '| Decile | Applicants | Defaults | Bad rate | Lift | Cumulative defaults captured |',
    '| --- | --- | --- | --- | --- | --- |',
    '| D10 (riskiest) | 4,613 | 1,291 | **27.99%** | **3.47×** | 34.7% |',
    '| D9 | 4,613 | 721 | 15.63% | 1.94× | 54.0% |',
    '| D8 | 4,612 | 488 | 10.58% | 1.31× | 67.1% |',
    '| D7 | 4,613 | 356 | 7.72% | 0.96× | 76.7% |',
    '| D6 | 4,612 | 264 | 5.72% | 0.71× | 83.8% |',
    '| D5–D2 | 18,451 | 570 | 3.09% avg | — | 99.1% |',
    '| D1 (safest) | 4,613 | 34 | **0.74%** | **0.09×** | 100% |',

    'Three operationally useful readings, none of which appear in the project:',

    '- **The riskiest decile defaults at 28% against a portfolio average of 8.1%** — a 3.5× concentration. '
    'Declining that decile alone removes 34.7% of all defaults while touching 10% of applicants.',
    '- **The top two deciles hold 54% of all defaults.** Reviewing 20% of the book manually would '
    'catch more than half the losses.',
    '- **The safest decile defaults at 0.74%**, one thirty-eighth the rate of the riskiest. This is where '
    'straight-through processing or pre-approved offers would be defensible.',

    '### 28.4 The cut-off decision',

    'The project ships a threshold of 0.50 with no justification. The audit derived the cost-optimal '
    'threshold from the repository\'s **own** cost assumptions, which are hard-coded in '
    '`src/evaluation.py`:',

    '[CODE]def calculate_business_cost(y_true, y_pred, fp_cost=1000, fn_cost=5000):\n'
    '    """fp_cost: coût d\'un faux positif (crédit refusé à tort)\n'
    '       fn_cost: coût d\'un faux négatif (défaut non détecté)"""[/CODE]',

    'This function is never called anywhere in the project. Applying its defaults to the test set gives:',

    '| Cost assumption | Optimal threshold | Cost at optimum | Cost at the shipped 0.50 | Avoidable loss |',
    '| --- | --- | --- | --- | --- |',
    '| FP €1,000 / FN €5,000 (the repository\'s own) | **0.65** | €15,442,000 | €17,522,000 | **€2,080,000** |',
    '| FP €1,000 / FN €10,000 | 0.50 | €23,522,000 | €23,522,000 | €0 |',
    '| FP €500 / FN €5,000 | 0.50 | €11,761,000 | €11,761,000 | €0 |',

    '> **Under the project\'s own stated costs, the shipped threshold is €2.08 million worse than optimal '
    'on a single 46,127-application test sample.** That is roughly 12% of total misclassification cost, '
    'thrown away by leaving `model.predict()` at its default. It is also the single highest-value, '
    'lowest-effort fix available: one number, no retraining.',

    'The sensitivity analysis is equally important. At a 1:10 cost ratio, 0.50 *is* optimal; at 1:5 it is '
    'not. **The right threshold depends entirely on a business parameter the project never elicited.** '
    'The recommendation is therefore not "use 0.65" but "elicit the ratio, then read the threshold off '
    'the curve" — and the curve now exists (figure in §25.2).',

    '### 28.5 Expected loss — why this chapter stops here',

    'The standard credit-risk decomposition is',

    '[EQ Expected Loss = PD × LGD × EAD]',

    '**This project implements only a PD-adjacent quantity, and not even a calibrated one.** It has no '
    'loss-given-default data (no recovery amounts, no collateral), no exposure-at-default data (no '
    'outstanding balance at the time of default — `AMT_CREDIT` is the amount approved at origination), '
    'and no maturity or lifetime dimension.',

    '! It would be a fabrication to present this project as touching expected loss, IFRS 9 staging, or '
    'regulatory capital. This report states plainly that it does not. Adding LGD and EAD would require '
    'data that is not present in the repository and could not be derived from it.',

    '## 29. Credit scorecard methodology — where it would fit, and that it is absent',

    'The audit searched exhaustively for scorecard machinery (§5.3) and found none. Since the audit brief '
    'asks the methodology to be explained only if applicable, this chapter states the position precisely '
    'and briefly, so that no reader is left with the impression the project contains something it does '
    'not.',

    '**What a scorecard build would have added, and what the project has instead:**',

    '| Scorecard step | Present here? | What the project does instead |',
    '| --- | --- | --- |',
    '| Coarse-classing / binning of every variable | no | raw continuous values, split by trees |',
    '| Weight of Evidence transformation | no | RobustScaler |',
    '| Information Value ranking and variable selection | no | no selection at all; all 153 features kept |',
    '| Logistic regression on WoE features | partially | logistic regression on scaled raw features, as a '
    'baseline only |',
    '| Score scaling to points (offset, factor, PDO) | no | raw probability output |',
    '| Reject inference | no | not applicable — the sample is accepts-only by construction |',
    '| Score-band monitoring / PSI | no | none |',

    'For completeness, the scaling relation a scorecard would use is',

    '[EQ Score = Offset + Factor · ln(Odds),  Factor = PDO / ln 2]',

    'but **no offset, factor, points-to-double-odds constant or base score exists anywhere in this '
    'repository**, and this formula must not be attributed to it.',

    '> The absence is defensible. Gradient boosting on raw features is the modern approach and it beats '
    'the linear baseline here by 0.02 AUC. The cost of the choice is regulatory: a scorecard is '
    'explainable by construction and a 300-tree ensemble is not, which is why Chapter 38 treats '
    'explainability as an obligation rather than a nicety.',

    '[PB]',

    '# Part VIII — Model Interpretability',

    '## 30. What the project did',

    '`04_SHAP_Interpretability.ipynb` is the most professional notebook in the repository: 29 cells, '
    'contiguous execution counters, no stale state, and a coherent narrative. It performs three things.',

    '**1. Native LightGBM importance.** `model.feature_importances_` for all 153 features, saved to '
    '`feature_importance.csv`, with a cumulative-importance curve establishing that 37 features carry '
    '80% and 72 carry 95%.',

    '**2. SHAP.** `shap.TreeExplainer` on a seeded random sample of 500 test rows — 0.9 seconds — '
    'producing dependence plots for the top six features, waterfall plots for the highest- and '
    'lowest-scoring applicants, a three-profile decision plot, and mean-|SHAP| importances saved to '
    '`shap_feature_importance.csv`.',

    '**3. Business narrative.** A printed summary translating the top features into plain language, and '
    'the observation that 25 features carry 80% of the SHAP importance.',

    '### 30.1 Reproduction check',

    'The audit re-ran the entire SHAP computation independently.',

    '| Check | Result |',
    '| --- | --- |',
    '| Maximum absolute deviation from the stored `shap_feature_importance.csv` | **9.98 × 10⁻¹⁷** |',
    '| Spearman rank correlation of the two rankings | **1.000000** |',
    '| SHAP additivity: max \\|base + Σφ − model log-odds\\| | **6.66 × 10⁻¹⁵** |',
    '| Expected value (base) | −0.5281 log-odds = 0.3709 probability |',

    '[TBL reports/tables/shap_reproduction_check.csv | The stored SHAP importances against this audit\'s '
    'independent recomputation, top 20 features. | 20 | feature,shap_importance,shap_recomputed,abs_delta]',

    '> Exact reproduction, and the additivity identity holds to machine precision. **The SHAP analysis is '
    'the most trustworthy artefact in the project.**',

    '### 30.2 The two rankings, and which to believe',

    '| Rank | LightGBM split count | Value | Mean \\|SHAP\\| | Value |',
    '| --- | --- | --- | --- | --- |',
    '| 1 | `PAYMENT_RATE` | 603 | **`EXT_SOURCE_MEAN`** | **0.4246** |',
    '| 2 | `DAYS_BIRTH` | 397 | `PAYMENT_RATE` | 0.1471 |',
    '| 3 | `CREDIT_DURATION` | 376 | `AMT_GOODS_PRICE` | 0.1425 |',
    '| 4 | `EXT_SOURCE_3` | 355 | `EXT_SOURCE_PROD` | 0.1210 |',
    '| 5 | `EXT_SOURCE_MEAN` | 336 | **`CODE_GENDER_M`** | **0.1181** |',
    '| 6 | `EXT_SOURCE_1` | 332 | `EXT_SOURCE_1` | 0.0939 |',
    '| 7 | `DAYS_ID_PUBLISH` | 303 | `EXT_SOURCE_3` | 0.0868 |',
    '| 8 | `EXT_SOURCE_PROD` | 288 | `AMT_ANNUITY` | 0.0837 |',
    '| 9 | `AMT_CREDIT` | 287 | `NAME_EDUCATION_TYPE_Higher education` | 0.0824 |',
    '| 10 | `EXT_SOURCE_2` | 268 | `FLAG_OWN_CAR` | 0.0819 |',
    '| Concentration | top 5 = 23.0%; 37 features → 80% | | top 5 = **36.0%**; 25 features → 80% | |',

    'The two disagree sharply, and the disagreement is informative rather than contradictory.',

    '- **`model.feature_importances_` in LightGBM defaults to `importance_type=\'split\'` — a count of how '
    'often a feature was used, not how much it changed predictions.** Nothing in the notebook states this, '
    'and the axis is labelled "Importance (Gain)", which is wrong: gain is a different setting that was '
    'not used. **Finding M-03.**',
    '- Split count rewards continuous features with many usable cut-points and penalises binary ones. '
    '`CODE_GENDER_M` can be split exactly once and ranks 25th by count — yet it is the **fifth strongest '
    'driver of actual predictions**.',
    '- `CREDIT_DURATION` ranks 3rd by count and 16th by SHAP: it is split on often because it is nearly a '
    'duplicate of `PAYMENT_RATE`, and contributes little of its own.',

    '> **Use the SHAP ranking.** It measures contribution to predictions, has a game-theoretic basis, and '
    'is additive per prediction. Two of the project\'s conclusions change when the correct ranking is '
    'used: the most important feature is `EXT_SOURCE_MEAN`, not `PAYMENT_RATE`; and **gender is the fifth '
    'most influential input to the model**, a fact invisible in the ranking the project actually reported.',

    '[PB]',

    '## 31. Additional interpretability performed during this audit',

    'Everything in this chapter is **new analysis** and formed no part of the original project.',

    '### 31.1 Beeswarm — direction as well as magnitude',

    '[FIGW reports/figures_new/F17_shap_beeswarm.png | 5.9 | **New analysis.** SHAP beeswarm for the top '
    '18 features over 500 test applicants. Each point is one applicant; horizontal position is that '
    'feature\'s contribution to the log-odds of default; colour is the feature\'s value. The project '
    'produced dependence, waterfall and decision plots but never a beeswarm, which is the single most '
    'informative SHAP view because it shows magnitude, direction and dispersion at once.]',

    '### 31.2 Direction of effect for every feature',

    'For each feature the audit computed the correlation between its value and its own SHAP contribution — '
    'a compact summary of whether higher values push risk up or down.',

    '[TBL reports/tables/shap_directionality.csv | **New analysis.** Direction of effect for the 20 '
    'strongest features, from the correlation between feature value and SHAP contribution. | 20 | feature,'
    'mean_abs_shap,corr_value_vs_shap,direction]',

    '| Feature | Direction | Correlation | Reads as |',
    '| --- | --- | --- | --- |',
    '| `EXT_SOURCE_MEAN` | lower risk as it rises | **−0.971** | better external scores, lower risk. '
    'Near-perfectly monotone |',
    '| `PAYMENT_RATE` | lower risk as it rises | −0.532 | shorter-tenor loans are safer |',
    '| `AMT_GOODS_PRICE` | lower risk as it rises | −0.847 | larger financed purchases go to better '
    'customers |',
    '| `CODE_GENDER_M` | **higher risk** | +0.930 | being male raises the predicted risk |',
    '| `NAME_EDUCATION_TYPE_Higher education` | lower risk | −0.952 | |',
    '| `FLAG_OWN_CAR` | lower risk | −0.960 | |',
    '| `DAYS_EMPLOYED` | lower risk as it rises | −0.805 | after `abs()`, longer tenure |',
    '| `AMT_ANNUITY` | **higher risk** | +0.777 | bigger instalments, more strain |',
    '| `AMT_CREDIT` | higher risk | +0.700 | |',
    '| `EXT_SOURCE_1` | **higher risk (non-monotone)** | +0.276 | **the imputation artefact of §14.4** — '
    'the 56% of rows filled with a single median break the relationship |',
    '| `DAYS_BIRTH` | weakly higher risk | +0.071 | after `abs()` this reads as *older = riskier*, the '
    'opposite of the raw-data relationship. See the sign-flip warning in §15, Step 5 |',

    '! The `DAYS_BIRTH` row is the practical demonstration of why the `abs()` transformation matters. In '
    'the raw data, older applicants are clearly safer (age-band default rates fall from 12.3% to 3.7%). '
    'After the sign flip the SHAP directionality reads the other way. Both are correct descriptions of '
    'their own coordinate system, and **anyone quoting one alongside the other will contradict '
    'themselves**. This is exactly the kind of trap an undocumented preprocessing step sets.',

    '### 31.3 Adverse-action-style reason codes',

    'One thing a credit model must eventually do is explain an individual decline. SHAP makes this '
    'mechanical, and the audit generated examples to demonstrate the capability the project has but never '
    'exercised.',

    '[TBL reports/tables/shap_reason_codes_examples.csv | **New analysis.** Reason codes for three '
    'applicants at different points of the score distribution, generated from per-applicant SHAP values. | '
    '3 | applicant,predicted_score,actual_outcome,top_3_reasons_increasing_risk,'
    'top_3_reasons_decreasing_risk]',

    '**Highest-scoring applicant in the sample (score 0.907; actually repaid).** Risk raised by '
    '`EXT_SOURCE_MEAN` (+0.789), `EXT_SOURCE_PROD` (+0.348) and `PAYMENT_RATE` (+0.218); reduced by '
    '`AMT_CREDIT` (−0.068) and `CODE_GENDER_M` (−0.062). Almost the entire decision rests on external '
    'bureau scores.',

    '**Lowest-scoring applicant (score 0.036; repaid).** Risk reduced by `EXT_SOURCE_MEAN` (−0.816), '
    '`PAYMENT_RATE` (−0.631) and `EXT_SOURCE_PROD` (−0.429).',

    '> Two observations. First, **the top and bottom of the score distribution are driven by the same '
    'three features in opposite directions**, which is a good sign for model stability. Second, **both '
    'extreme cases actually repaid** — the highest-risk applicant in a 500-row sample did not default. '
    'That is not a defect; at a 28% bad rate in the top decile, most high-scoring applicants repay. It '
    'is a useful antidote to over-reading individual explanations.',

    '### 31.4 What interpretability the project still lacks',

    '- **No logistic-regression coefficients**, though they are sitting in a 6 KB artefact.',
    '- **No partial-dependence or ICE plots** (SHAP dependence plots are related but not the same).',
    '- **No decision-tree rule export**, though a depth-10 readable tree exists.',
    '- **No global surrogate model** to approximate the ensemble with something explainable.',
    '- **No stability analysis** — SHAP was computed on one 500-row sample with no assessment of how much '
    'the ranking moves under resampling.',
    '- **No counterfactual or actionability analysis** — "what would this applicant need to change".',

    '[PB]',

    '# Part IX — Software and Application Layer',

    '## 32. There is no application — the evidence',

    'The audit brief asks for every screen of any application to be documented individually. **This '
    'project has no application, no API, no dashboard, no database and no user interface of any kind.** '
    'Because that is a negative claim, it was established by exhaustive search rather than by inspection.',

    '### 32.1 Method',

    'Every `.py`, `.ipynb`, `.md`, `.txt`, `.bat`, `.sh`, `.yml`, `.yaml`, `.cfg` and `.toml` file in the '
    'repository was pattern-matched against thirteen capability signatures.',

    '[TBL reports/tables/capability_search.csv | Exhaustive capability search across every text-bearing '
    'file in the repository. The only hits outside the audit brief document itself are a Streamlit line '
    'in `requirements.txt` and two `joblib.load` calls. | 13 | capability,result]',

    '| Capability | Pattern searched | Result |',
    '| --- | --- | --- |',
    '| Flask | `from flask`, `import flask` | **not found** |',
    '| FastAPI | `fastapi` | not found in code |',
    '| Django | `django` | not found in code |',
    '| Streamlit | `streamlit` | **only in `requirements.txt`**, as a commented "optional dashboard" '
    'dependency — no import, no script |',
    '| Dash / Plotly Dash | `import dash`, `from dash` | **not found** |',
    '| Gradio | `gradio` | **not found** |',
    '| Database driver | `sqlalchemy`, `psycopg2`, `sqlite3`, `pymysql`, `pymongo`, `CREATE TABLE` | '
    '**not found** |',
    '| HTTP route or server | `@app.route`, `@router.`, `uvicorn`, `gunicorn` | **not found** |',
    '| Test framework | `import pytest`, `from unittest`, `def test_` | **not found** |',
    '| Docker | `FROM python:`, `docker` | not found in code |',
    '| CI configuration | `github/workflows`, `gitlab-ci`, `jenkins` | **not found** |',
    '| Experiment tracking | `mlflow`, `dvc`, `wandb` | not found in code |',
    '| Model loading for inference | `joblib.load` | **2 hits**: notebook 04 (analysis) and '
    '`src/modeling.py` (`ModelSaver.load_model`, never called) |',

    'There are also no HTML, CSS, JavaScript, template, static-asset, `.env`, `Procfile`, `serverless.yml`, '
    '`app.yaml` or Kubernetes manifest files anywhere. The complete file inventory in Appendix A confirms '
    'this: the repository contains CSV, ZIP, JOBLIB, IPYNB, PNG, PY, MD, JSON, TSV, BAT, SH, TXT and one '
    'TFEVENTS file. Nothing else.',

    '### 32.2 The one place a dashboard was contemplated',

    '`requirements.txt` contains:',

    '[CODE]# Optional: Dashboard (if needed)\n'
    'streamlit==1.29.0[/CODE]',

    'That comment is the entire trace of an application layer in this project. No corresponding code was '
    'ever written. `README.md` also lists "Business metrics" and `PROJECT_SUMMARY.md` promises "Rapports '
    'visuels automatiques" — both refer to the matplotlib figure functions in `src/visualization.py`, not '
    'to any interface.',

    '### 32.3 Consequence for this report',

    'Chapters that the audit brief anticipates — per-screen documentation, UI components, user actions, '
    'error states, API endpoint inventory, authentication flows, ER diagrams, database lifecycle — have '
    'no subject matter here. Rather than pad them with speculation, this report replaces them with '
    'Chapter 33, which documents the inference path that *does* exist and specifies precisely what is '
    'missing.',

    '> **Deliberately not written:** an API endpoint table, a database schema, a screenshot catalogue or '
    'an authentication workflow. **No screenshots of any application appear in this report because there '
    'is no application to photograph.** The figures in Appendix H are the project\'s own notebook outputs '
    'and this audit\'s analyses. Inventing any of the above would violate the brief\'s golden rule.',

    '## 33. The inference path that exists, and the six pieces missing',

    '[FIG reports/diagrams/D06_inference_path.png | The end-to-end scoring path as it exists today, and '
    'the six components that would be required before this model could score a live applicant.]',

    '### 33.1 What scoring one applicant requires today',

    '1. Obtain 122 raw fields in the exact Kaggle schema.',
    '2. **Re-implement preprocessing steps 2 to 9 by hand** from the notebook — dropping the same 17 '
    'columns, imputing with the *same medians* (which were never saved), fixing the sentinel, applying '
    '`abs()` to five columns, replacing `XNA`, encoding categoricals in the same order, and building the '
    'twelve engineered features with the exact `+1` denominators.',
    '3. Load `label_encoders.joblib` and apply it — noting that `LabelEncoder.transform` **raises on any '
    'unseen category**, so a new occupation type crashes the pipeline.',
    '4. Order the columns to match `feature_names.json` exactly, because LightGBM matches by position.',
    '5. Load `scaler.joblib` and transform.',
    '6. Load `best_model.joblib` and call `predict_proba`.',
    '7. Interpret the result knowing it is inflated roughly 4.9× (Chapter 26).',

    '### 33.2 The six missing pieces',

    '| # | Missing | Why it matters | Effort |',
    '| --- | --- | --- | --- |',
    '| 1 | A serialised end-to-end `Pipeline` | Steps 2–9 exist only as notebook cells; the imputation '
    'medians are not saved anywhere, so they cannot even be reproduced without re-reading the training '
    'data | 1–2 days |',
    '| 2 | Probability calibration | The score is not a PD (Chapter 26) | 1 hour |',
    '| 3 | A business-justified cut-off | 0.50 is a library default worth €2.08M against the '
    'cost-optimal point (§28.4) | 1 day, mostly stakeholder time |',
    '| 4 | An input contract and validation | Nothing checks dtypes, ranges, column order or unseen '
    'categories; failures would be silent or crashing, not graceful | 2–3 days |',
    '| 5 | A serving surface — API, batch scorer or CLI | There is no way to invoke the model except by '
    'writing new code | 2–3 days |',
    '| 6 | Monitoring, versioning and logging | No registry, no drift detection, no prediction store, no '
    'audit trail | 1–2 weeks |',

    '> Items 1 and 2 together are roughly two days of work and would take the project from "a model file '
    'exists" to "a model can be called". **They are the highest-leverage work available anywhere in this '
    'repository**, and neither requires retraining anything.',

    '[PB]',

    '# Part X — Testing and Validation',

    '## 34. Test inventory',

    '### 34.1 What exists',

    '| Test type | Present | Evidence |',
    '| --- | --- | --- |',
    '| Unit tests | **none** | no `tests/` directory; no `def test_` anywhere; no pytest or unittest import |',
    '| Integration tests | **none** | |',
    '| Data validation tests | **none** | no schema check, no Great Expectations, no assertion on shape, '
    'dtype or range |',
    '| Model tests | **none** | no assertion that AUC exceeds a floor, no regression test on a fixed '
    'input |',
    '| UI / API / end-to-end tests | **not applicable** | no UI or API exists |',
    '| CI pipeline | **none** | no workflow file, no `.git` |',

    '! **`COMMANDS.md` documents a test workflow that has no subject**: it instructs the reader to '
    '`pip install pytest`, notes "Créer des tests unitaires (exemple) — tests/test_data_processing.py", '
    'and gives `pytest tests/` and `pytest --cov=src tests/`. There is no `tests/` directory and never '
    'was. Running `pytest tests/` in this repository produces `ERROR: file or directory not found`.',

    '### 34.2 Informal verification the project does perform',

    'To be fair to the project, it is not entirely unchecked. The notebooks contain several assertions in '
    'the form of printed diagnostics:',

    '- Post-imputation: `print(f"Valeurs manquantes restantes: {remaining_missing}")` → 0.',
    '- Post-split: the default rate is printed for all three partitions (8.07% / 8.07% / 8.07%).',
    '- Post-SMOTE: class counts are printed before and after.',
    '- Post-encoding: the number of new columns is printed.',
    '- `try/except` guards around data loading, SHAP import, Plotly rendering and cross-validation.',

    '**These are diagnostics, not tests.** They print a value for a human to read; nothing fails, nothing '
    'blocks, and nothing is checked on a later run. The `try/except` guards are actively harmful in two '
    'places: the bare `except` in notebook 02 that hides the missing `DataLoader` method (§7.2), and the '
    'guard around `cross_val_score` that converts LightGBM\'s feature-name failure into a silently '
    'skipped model.',

    '### 34.3 What this audit executed in place of a test suite',

    'Since no tests exist, the audit built and ran its own verification programme. This is the closest '
    'thing to a test report that can honestly be produced for this repository.',

    '| # | Verification | Result |',
    '| --- | --- | --- |',
    '| 1 | Dataset profile recomputed from source (`audit_01`) | **pass** — all 12 documented dataset '
    'claims confirmed |',
    '| 2 | All 7 model artefacts loaded and hyper-parameters extracted (`audit_02`) | **pass** — 7/7 load '
    'under library versions 1–5 minor releases newer |',
    '| 3 | All 6 models re-scored on validation and test (`audit_03`) | **pass** — every recorded metric '
    'reproduced, max deviation 5.6 × 10⁻¹⁷ |',
    '| 4 | Threshold sweep, calibration, risk bands, bootstrap CIs (`audit_04`) | **pass** — 19 operating '
    'points, 10 calibration bins, 6 bootstrap intervals |',
    '| 5 | Subgroup performance analysis (`audit_05`) | **pass** — 14 subgroups |',
    '| 6 | Smoke test of every class and method in `src/` (`audit_06`) | **44 pass, 2 fail** — the missing '
    '`load_application_train`, and the broken documented pipeline |',
    '| 7 | Four controlled experiments E1–E4 (`audit_07`) | **pass** — including an independent '
    'reimplementation reproducing test AUC 0.77111 |',
    '| 8 | Data dictionary construction (`audit_08`) | **pass** — 122 variables × 20 attributes |',
    '| 9 | Report figures (`audit_09`, `audit_14`) | **pass** — 21 figures |',
    '| 10 | Diagrams (`audit_10`) | **pass** — 8 diagrams |',
    '| 11 | File, code and notebook inventory (`audit_11`) | **pass** — 98 original files catalogued with '
    'MD5 |',
    '| 12 | 28 documentation claims verified against the repository (`audit_12`) | **6 contradicted, 4 '
    'met, 3 confirmed, 15 other verdicts** |',
    '| 13 | SHAP re-run and extended (`audit_13`) | **pass** — reproduction to 10⁻¹⁷, additivity to 10⁻¹⁵ |',

    '### 34.4 The tests this project most needs',

    'Ordered by value per hour of effort:',

    '1. **A schema test** on `application_train.csv`: 307,511 rows, 122 columns, `TARGET` ∈ {0,1}, '
    '`SK_ID_CURR` unique. Would have caught the synthetic-fallback contamination of Chapter 9 instantly.',
    '2. **A no-leakage test**: assert that any statistic used in preprocessing was fitted on training '
    'indices only. Would have caught all four leakage points.',
    '3. **A model-regression test**: load `best_model.joblib`, score a fixed 100-row fixture, assert the '
    'predictions match a stored vector to 10⁻⁹. Would catch any silent breakage from a library upgrade — '
    'and would have caught the feature-name mismatch of §20.5.',
    '4. **A performance-floor test**: assert test AUC ≥ 0.75, the project\'s own stated success criterion.',
    '5. **Unit tests for the twelve engineered features** on hand-computed examples. Would have caught the '
    '`CREDIT_DURATION` / `CREDIT_DURATION_YEARS` divergence of §16.1.',
    '6. **A round-trip test** for `ModelSaver.save_model` / `load_model` — which would have revealed the '
    '`.pkl` versus `.joblib` extension mismatch.',
    '7. **A pipeline smoke test** running the documented `examples.py` recipe end to end. Would have '
    'caught the `AGE_GROUP` defect that makes the project\'s own usage example fail.',

    '> Findings 5, 6 and 7 are notable because **each corresponds to a real defect that this audit found '
    'and that a single test would have prevented.** The absence of tests is not a theoretical weakness '
    'here; it is the direct cause of at least three of the defects in this report.',

    '[PB]',

    '# Part XI — Ethics, Fairness and Responsible Credit ML',

    '## 35. Why this chapter is mandatory',

    'This model assigns risk scores to individuals seeking consumer credit. Even as an educational '
    'exercise, the artefact is a working classifier over protected and proxy attributes, trained on real '
    'consumer records, and capable of producing decisions. That is enough to require the analysis. '
    '**Nothing resembling this chapter exists anywhere in the repository.**',

    '## 36. Sensitive and proxy attributes present in the data',

    '| Attribute | Column(s) | Status in most jurisdictions | Used by the model? |',
    '| --- | --- | --- | --- |',
    '| **Gender** | `CODE_GENDER` | protected almost everywhere | **yes** — `CODE_GENDER_M` is the **5th '
    'most influential feature by SHAP** |',
    '| **Age** | `DAYS_BIRTH`, `AGE_YEARS` | protected in many jurisdictions | **yes** — ranks 2nd and '
    '28th by split count |',
    '| **Marital status** | `NAME_FAMILY_STATUS` (5 dummies) | protected in several jurisdictions | '
    '**yes** — `NAME_FAMILY_STATUS_Married` ranks 15th by SHAP |',
    '| **Family composition** | `CNT_CHILDREN`, `CNT_FAM_MEMBERS`, `CHILDREN_RATIO` | proxy for '
    'family/maternity status | yes, weakly |',
    '| **Geography** | `REGION_POPULATION_RELATIVE`, `REGION_RATING_CLIENT(_W_CITY)`, 6 address-mismatch '
    'flags | strong proxy for ethnicity and socio-economic status | **yes** — region rating ranks 23rd '
    'by SHAP |',
    '| **Education** | `NAME_EDUCATION_TYPE` (4 dummies) | proxy for class and, often, ethnicity | '
    '**yes** — 9th by SHAP |',
    '| **Housing tenure** | `NAME_HOUSING_TYPE` (5 dummies) | wealth proxy | yes |',
    '| **Occupation / employer** | `OCCUPATION_TYPE`, `ORGANIZATION_TYPE` | proxy for class and migration '
    'status | yes |',
    '| **Social circle defaults** | `DEF_30/60_CNT_SOCIAL_CIRCLE` | **guilt by association** — risk '
    'assigned from other people\'s behaviour | yes, weakly |',
    '| **Building characteristics** | 47 columns | strong neighbourhood/wealth proxy | weakly |',

    '> **`DEF_30_CNT_SOCIAL_CIRCLE` deserves separate mention.** The Kaggle dictionary defines it as "How '
    'many observation of client\'s social surroundings defaulted on 30 DPD". A model that raises an '
    'applicant\'s risk because their acquaintances defaulted is making an associative judgement about a '
    'person on the basis of others\' conduct. Its contribution here is small, but its presence should be '
    'a deliberate decision, and in this project it is not a decision at all — the column is simply in the '
    'file.',

    '! **Removing these columns would not solve the problem.** Gradient boosting on 153 correlated '
    'features reconstructs protected characteristics from proxies with high fidelity: `DAYS_EMPLOYED`, '
    '`DAYS_ID_PUBLISH`, `NAME_INCOME_TYPE_Pensioner` and `FLAG_EMP_PHONE` jointly reconstruct age almost '
    'exactly. **Fairness must be measured on outcomes, not assumed from feature exclusion.** That is what '
    'the next chapter does.',

    '## 37. Measured subgroup behaviour',

    'This is **new analysis**. The audit recovered the protected attributes from the scaled test matrix '
    'by inverting the `RobustScaler` (verified: recovered ages range 20.5–69.1 years, matching the raw '
    'data exactly; recovered male share 34.0%, matching `CODE_GENDER` counts), then measured the shipped '
    'model\'s behaviour within each group at the shipped threshold of 0.50.',

    '[TBL reports/tables/fairness_subgroups_test.csv | **New analysis.** Model behaviour within 14 '
    'subgroups of the test partition at threshold 0.50: group size, realised default rate, mean predicted '
    'score, AUC, rejection rate, and the two equalised-odds rates. | 14 | group,n,actual_default_rate,'
    'mean_pred_prob,auc,rejection_rate,TPR_recall,FPR]',

    '[FIG reports/figures_new/F14_fairness_subgroups.png | **New analysis.** Left: model rejection rate '
    'against realised default rate for eight subgroups. Right: false-positive and true-positive rates by '
    'group — the equalised-odds view. In every pairing the model\'s rejection-rate disparity is larger '
    'than the underlying risk disparity.]',

    '### 37.1 The three headline disparities',

    '| Comparison | Rejection rate | Ratio | Actual default rate | Ratio | FPR gap | TPR gap |',
    '| --- | --- | --- | --- | --- | --- | --- |',
    '| Male vs Female | 41.5% vs 24.8% | **1.67×** | 10.2% vs 7.0% | 1.47× | **+15.3 pp** | +16.3 pp |',
    '| Under 30 vs 60+ | 50.2% vs 12.8% | **3.92×** | 11.0% vs 4.9% | 2.25× | **+35.1 pp** | +39.7 pp |',
    '| No higher education vs higher education | 34.8% vs 17.1% | **2.04×** | 9.0% vs 5.2% | 1.75× | '
    '**+16.2 pp** | +17.1 pp |',

    '### 37.2 How to read these numbers honestly',

    'Three statements, in increasing strength, and the evidence supports only the first two.',

    '**1. The disparities are real and large.** An applicant under 30 is 3.9 times more likely to be '
    'declined than one over 60. This is measured, not inferred.',

    '**2. The model amplifies the underlying risk difference.** In all three comparisons the *rejection*-'
    'rate ratio exceeds the *default*-rate ratio: 1.67 against 1.47 for gender, 3.92 against 2.25 for '
    'age, 2.04 against 1.75 for education. **A single global threshold applied to a score with different '
    'distributions per group produces disparate impact even when the ranking is equally good in every '
    'group** — and the ranking *is* equally good: group AUCs range only from 0.740 (60+) to 0.783 '
    '(higher education).',

    '**3. The model is discriminatory.** ✗ **This report does not make that claim, and the evidence does '
    'not support it.** The observed disparities track genuine differences in realised default rates in '
    'the sample. Whether the amplification constitutes unlawful disparate impact depends on jurisdiction, '
    'on whether the business justification is documented, and on whether a less discriminatory '
    'alternative exists — three questions that require legal and business input, not statistics.',

    '> **What the evidence does establish is an obligation.** The disparities are large enough that any '
    'use of this model in a real lending decision would require them to be measured, documented, and '
    'either justified or mitigated. **The project measures none of them, and could not have done so with '
    'the artefacts it produces.** That gap — not the disparities themselves — is the finding.',

    '### 37.3 Mitigations available, and their costs',

    '| Approach | What it does | Cost |',
    '| --- | --- | --- |',
    '| Group-specific thresholds | equalises rejection rates or FPRs across groups | may itself be '
    'unlawful (explicit use of a protected attribute) |',
    '| Fairness-constrained training (e.g. exponentiated gradient) | optimises accuracy subject to an '
    'equalised-odds constraint | typically 1–3% AUC |',
    '| Reject-option classification near the boundary | routes ambiguous cases to human review | '
    'operational cost, no AUC loss |',
    '| Dropping the protected column | removes `CODE_GENDER` | **largely ineffective** — proxies '
    'reconstruct it; measure before and after rather than assuming |',
    '| Documented business justification + monitoring | the regulatory-compliance path | process cost |',

    '## 38. Privacy, governance and regulatory exposure',

    '### 38.1 Privacy',

    '| Aspect | Finding |',
    '| --- | --- |',
    '| Direct identifiers | none — `SK_ID_CURR` is a surrogate key, no names, addresses or document numbers |',
    '| Quasi-identifiers | **many** — the combination of exact age in days, gender, occupation, '
    'organisation type, region rating, family size and building characteristics is likely unique for a '
    'substantial share of the 307,511 records |',
    '| Re-identification risk | non-trivial in principle, low in practice given the data is public and '
    'already anonymised at source |',
    '| Data minimisation | **not applied** — all 122 columns are ingested; the model needs 25 for 80% of '
    'its SHAP importance |',
    '| Retention / deletion policy | **none** |',
    '| Licence compliance | **not verifiable** (§10.3) — Kaggle competition terms are neither referenced '
    'nor reproduced |',
    '| Data in the deliverable | the repository as shipped contains **3.1 GB of real consumer records**, '
    'and `CREER_ARCHIVE.bat` offers to package all of it for transfer via WeTransfer, Google Drive or '
    'Mega |',

    '! That last row is the concrete privacy finding. The archive script\'s "full" option bundles the '
    'entire raw dataset and recommends consumer file-sharing services. For public Kaggle data the '
    'practical risk is low, but **the pattern — bundle everything, ship via a link — is exactly what '
    'should not become a habit with real portfolio data.**',

    '### 38.2 Governance gaps',

    '| Requirement in any model-risk framework | Present? |',
    '| --- | --- |',
    '| Documented model purpose and scope | partially — six documents, mutually inconsistent |',
    '| Data lineage and versioning | **no** |',
    '| Documented development standard | **no** |',
    '| Independent validation | **no** — this audit is the first |',
    '| Performance monitoring plan | **no** |',
    '| Drift detection | **no** — and impossible without dates |',
    '| Model inventory / registry | **no** |',
    '| Change control | **no** — no version control at all |',
    '| Human oversight in the decision | **not applicable** — no decision process exists |',
    '| Adverse-action explanation capability | **latent** — SHAP makes it possible; nothing implements it |',
    '| Fairness assessment | **no** |',
    '| Approval and sign-off record | **no** |',

    '### 38.3 If this model were ever to be deployed',

    'Stated as requirements, not as criticism of an educational project.',

    '1. **Document the target definition.** X and Y in "late by more than X days on one of the first Y '
    'instalments" must be known. Without them the model cannot be validated against a policy.',
    '2. **Calibrate, then choose a cut-off from cost and fairness curves jointly.**',
    '3. **Establish out-of-time validation.** The random split is not sufficient evidence of stability.',
    '4. **Resolve the `EXT_SOURCE` provenance question** (§12.3). Three unexplained vendor scores drive '
    'the model; a regulator will ask what they are.',
    '5. **Implement adverse-action explanations** from SHAP, and validate that the top reasons are '
    'intelligible to an applicant.',
    '6. **Measure fairness before deployment and monitor it after.**',
    '7. **Keep the logistic-regression baseline as a challenger.** It costs 0.02 AUC and is fully '
    'explainable; if the ensemble cannot be justified against it, use it.',
]
