# -*- coding: utf-8 -*-
"""Report content, part C: Part III continued (EDA), Part IV (preparation), Part V (modelling)."""

BLOCKS = [
    '## 13. Data dictionary',

    'A complete 122-row data dictionary was constructed for this audit by joining three sources: the '
    'official Kaggle column descriptions in `HomeCredit_columns_description.csv`, statistics computed '
    'directly from `application_train.csv`, and the fate of each column inside this project\'s own '
    'pipeline. It carries 20 attributes per variable and is reproduced in full in **Appendix B**; the '
    'generator is `reports/report_sources/audit_08_data_dictionary.py`.',

    'The pipeline-fate column is the part that does not exist anywhere else. It records, per variable, '
    'whether the column was dropped and why, which encoding it received, which transformations were '
    'applied in what order, and what importance the final model assigned to it. The distribution of '
    'fates across the 122 columns is:',

    '| Fate in this project\'s pipeline | Columns |',
    '| --- | --- |',
    '| kept as numeric (median-imputed where needed, then scaled) | 88 |',
    '| **dropped** — more than 60% missing | 17 |',
    '| one-hot encoded with `drop_first` (10 variables → 38 dummies) | 10 |',
    '| label-encoded, binary | 3 |',
    '| label-encoded, high cardinality (> 10 levels) | 2 |',
    '| the target | 1 |',
    '| **dropped** — identifier | 1 |',

    '### 13.1 The variable groups, and what each one is for',

    'The 122 columns fall into nine coherent blocks. Naming them makes the dataset far easier to reason '
    'about than a flat list of 122 names.',

    '| # | Block | Columns | Examples | Role in the model |',
    '| --- | --- | --- | --- | --- |',
    '| 1 | Identifier and label | 2 | `SK_ID_CURR`, `TARGET` | both removed from `X` |',
    '| 2 | Contract and amounts | 5 | `NAME_CONTRACT_TYPE`, `AMT_INCOME_TOTAL`, `AMT_CREDIT`, '
    '`AMT_ANNUITY`, `AMT_GOODS_PRICE` | the financial core; source of five engineered ratios |',
    '| 3 | Demographics | 8 | `CODE_GENDER`, `DAYS_BIRTH`, `CNT_CHILDREN`, `CNT_FAM_MEMBERS`, '
    '`NAME_FAMILY_STATUS`, `NAME_EDUCATION_TYPE`, `NAME_HOUSING_TYPE`, `NAME_TYPE_SUITE` | strong, and '
    'the source of the fairness exposure in Chapter 37 |',
    '| 4 | Employment | 4 | `DAYS_EMPLOYED`, `OCCUPATION_TYPE`, `ORGANIZATION_TYPE`, `NAME_INCOME_TYPE` | '
    'contains the 365243 sentinel |',
    '| 5 | Contactability flags | 7 | `FLAG_MOBIL`, `FLAG_EMP_PHONE`, `FLAG_WORK_PHONE`, '
    '`FLAG_CONT_MOBILE`, `FLAG_PHONE`, `FLAG_EMAIL`, `DAYS_LAST_PHONE_CHANGE` | weak individually; '
    '`FLAG_EMP_PHONE` proxies employment almost perfectly |',
    '| 6 | Geography and address consistency | 8 | `REGION_POPULATION_RELATIVE`, `REGION_RATING_CLIENT`, '
    '`REG_CITY_NOT_LIVE_CITY`, `LIVE_CITY_NOT_WORK_CITY`, … | address mismatches are mild risk markers |',
    '| 7 | External bureau scores | 3 | `EXT_SOURCE_1/2/3` | **the strongest predictors in the dataset** |',
    '| 8 | Building / housing characteristics | 47 | `APARTMENTS_AVG/MODE/MEDI`, `COMMONAREA_*`, '
    '`WALLSMATERIAL_MODE`, … | ~50–70% missing, threefold redundancy, weak signal |',
    '| 9 | Documents, social circle, bureau enquiries | 30 | `FLAG_DOCUMENT_2..21`, '
    '`OBS/DEF_30/60_CNT_SOCIAL_CIRCLE`, `AMT_REQ_CREDIT_BUREAU_*` | sparse; `DEF_*_CNT_SOCIAL_CIRCLE` '
    '("how many people in the applicant\'s social circle defaulted") is conceptually the most '
    'interesting and is barely used |',

    '### 13.2 The fifteen variables that matter most, in plain language',

    '| Variable | Meaning | Missing | Corr. with target | LightGBM rank | SHAP rank |',
    '| --- | --- | --- | --- | --- | --- |',
    '| `EXT_SOURCE_2` | normalised score from external source 2 | 0.21% | −0.161 | 10 | 19 |',
    '| `EXT_SOURCE_3` | normalised score from external source 3 | 19.83% | −0.179 | 4 | 7 |',
    '| `EXT_SOURCE_1` | normalised score from external source 1 | **56.38%** | −0.155 | 6 | 6 |',
    '| `DAYS_BIRTH` | age, as negative days from application | 0% | +0.078 | 2 | 14 |',
    '| `AMT_ANNUITY` | the periodic instalment | 12 rows | +0.012 | 13 | 8 |',
    '| `AMT_CREDIT` | the approved credit amount | 0% | −0.030 | 9 | 12 |',
    '| `AMT_GOODS_PRICE` | price of the financed goods | 0.09% | −0.040 | 11 | 3 |',
    '| `AMT_INCOME_TOTAL` | declared annual income | 0% | −0.003 | 21 | 43 |',
    '| `DAYS_EMPLOYED` | employment tenure, negative days | 0% (18% sentinel) | −0.045 | 15 | 11 |',
    '| `DAYS_ID_PUBLISH` | days since the identity document was issued | 0% | +0.052 | 7 | 13 |',
    '| `DAYS_REGISTRATION` | days since the last registration change | 0% | +0.042 | 16 | 32 |',
    '| `DAYS_LAST_PHONE_CHANGE` | days since the phone number changed | 1 row | +0.055 | 12 | 21 |',
    '| `CODE_GENDER_M` (dummy) | applicant is male | 0% | — | 25 | **5** |',
    '| `NAME_EDUCATION_TYPE_Higher education` (dummy) | holds a higher-education qualification | 0% | — | 30 | 9 |',
    '| `REGION_RATING_CLIENT_W_CITY` | Home Credit\'s own 1–3 region rating | 0% | +0.061 | 41 | 23 |',

    '> **`DAYS_ID_PUBLISH` deserves comment because it is counter-intuitive and ranks seventh.** It is '
    'the number of days since the applicant\'s identity document was last issued or replaced. Its '
    'positive correlation with default means applicants whose ID was issued longer ago are riskier — '
    'which is largely an age proxy, since ID renewal is age-linked. This is a good example of a feature '
    'that a model exploits happily and that a credit committee would want explained before approving '
    'the model.',

    '[PB]',

    '## 14. Exploratory data analysis',

    'This chapter separates two things that are easily conflated: what the **original project\'s EDA '
    'notebook** established, and what **this audit computed** to fill its gaps and correct its errors. '
    'Every figure below is labelled with which it is.',

    '### 14.1 What the original EDA covered',

    '`01_EDA.ipynb` is a 38-cell notebook with a table of contents and eleven planned figures. Its '
    'coverage is genuinely broad — target distribution, missingness, univariate distributions, box-plot '
    'outlier detection, categorical cardinality, bivariate violin plots with Mann-Whitney tests, a '
    'correlation matrix, the `DAYS_EMPLOYED` anomaly, an `EXT_SOURCE` section, interactive Plotly charts, '
    'age and income segmentation, and formal statistical tests. As a *plan*, it is a good EDA.',

    'As an *execution*, three of its eleven sections are unusable, for the reasons established in '
    'Chapter 9:',

    '| Section | Status | Reason |',
    '| --- | --- | --- |',
    '| Target, missingness, distributions, outliers, categoricals, bivariate | **valid** | genuine '
    '307,511-row output, verified against independent recomputation |',
    '| Correlation / multicollinearity (fig. 08) | **invalid** | rendered from the synthetic frame; '
    'conclusion "no multicollinearity" is false |',
    '| `DAYS_EMPLOYED` anomaly (fig. 09) | **invalid** | rendered from the synthetic frame; the anomaly '
    'it plots was absent from the data it plotted |',
    '| `EXT_SOURCE` analysis (fig. 10) | **never produced** | the cell reported "no EXT_SOURCE variable '
    'found" |',
    '| Plotly interactive charts | **produced no output** | three figures were constructed; none rendered |',
    '| Age / income segmentation (fig. 11) | **valid** | real 307,511-row output |',
    '| Statistical tests | **valid but truncated** | Mann-Whitney on `numerical_cols[:15]` and chi-square '
    'on `categorical_cols[:10]` only; the 15 rows saved to `statistical_tests.csv` include `OWN_CAR_AGE`, '
    'which the pipeline later drops |',

    '### 14.2 The original EDA\'s substantive findings, verified',

    'Where the notebook\'s numbers are real, they are also correct. The audit re-derived each:',

    '| Notebook finding | Recomputed | Match |',
    '| --- | --- | --- |',
    '| 307,511 rows × 122 columns | 307,511 × 122 | ✔ |',
    '| 91.93% / 8.07% class split, ratio 11.39:1 | 91.927% / 8.073%, 11.387:1 | ✔ |',
    '| 67 columns with missing values | 67 | ✔ |',
    '| 105 numeric and 16 categorical predictors | 105 numeric (excl. target and ID), 16 object | ✔ |',
    '| `ORGANIZATION_TYPE` has 58 levels, `OCCUPATION_TYPE` 18 | 58 and 18 (19 after `Unknown` fill) | ✔ |',
    '| Age-band default rates 12.30 / 10.67 / 8.40 / 7.06 / 5.41 / 3.73 % | identical to 2 d.p. | ✔ |',
    '| Income-quintile default rates 8.21 / 8.59 / 8.68 / 8.06 / 6.52 % | identical | ✔ |',

    '> The income result is more interesting than the notebook makes of it. Default rate is **essentially '
    'flat across the first four income quintiles** (8.21%, 8.59%, 8.68%, 8.06%) and only drops in the top '
    'quintile (6.52%). Raw income is a weak predictor on its own — which is exactly why the engineered '
    '*ratios* that combine income with loan size (`ANNUITY_INCOME_RATIO`, `CREDIT_INCOME_RATIO`) are more '
    'useful than income itself, and why `AMT_INCOME_TOTAL` ranks only 21st in the final model. The project '
    'built the right features without ever articulating this reasoning.',

    '### 14.3 New analysis: the two corrected figures',

    '[FIG reports/figures_new/F18_days_employed_corrected.png | **New analysis, replacing the invalid '
    'figure 09.** The `DAYS_EMPLOYED` sentinel plotted against the real 307,511-row dataset. Left: the '
    'sentinel value 365243 sits 20× beyond the legitimate range and compresses everything else into one '
    'bar. Centre: with it removed, the true employment-tenure distribution is visible. Right: the crucial '
    'point the original figure could not show — sentinel rows default at **5.40%** against **8.66%** for '
    'everyone else, so the "anomaly" is a strongly protective signal, not noise.]',

    '[FIG reports/figures_new/F19_collinearity_corrected.png | **New analysis, replacing the invalid '
    'figure 08.** Left: the 21-column slice the notebook\'s cell actually examined, with the four pairs '
    'exceeding |r| = 0.8 outlined in black — the notebook reported none of them. Right: the 14 strongest '
    'collinear pairs across all 106 numeric columns; **112 pairs exceed 0.8 in total**. The `*_AVG` ~ '
    '`*_MEDI` building pairs are the same quantity measured twice.]',

    '### 14.4 New analysis: what the original EDA did not examine',

    '[FIG reports/figures_new/F20_default_rate_all_categories.png | **New analysis.** Observed default '
    'rate for every level of the ten main categorical variables with at least 200 applicants, sorted. '
    'The original notebook plotted six variables and computed no rates at all. The spread runs from '
    '**4.83%** (Accountants) to **17.15%** (Low-skill Laborers), a 3.6-fold range, and every ordering in '
    'it is consistent with credit intuition — itself a good sign for the data quality.]',

    'The most decision-relevant patterns, all newly computed here:',

    '| Cut | Highest risk | Lowest risk | Spread |',
    '| --- | --- | --- | --- |',
    '| Education | Lower secondary **10.93%** | Academic degree **1.83%** (n=164) | 6.0× |',
    '| Housing | Rented apartment **12.31%** | Office apartment **6.57%** | 1.9× |',
    '| Family status | Civil marriage **9.94%** | Widow **5.82%** | 1.7× |',
    '| Income type | Working **9.59%** | Pensioner **5.39%** | 1.8× |',
    '| Contract | Cash loans **8.35%** | Revolving loans **5.48%** | 1.5× |',
    '| Age | under 25 **12.30%** | 65+ **3.73%** | 3.3× |',
    '| Gender | Male **10.14%** | Female **7.00%** | 1.4× |',
    '| Car ownership | no car **8.50%** | owns car **7.24%** | 1.2× |',

    '[FIG reports/figures_new/F04_default_rate_segments.png | **New analysis.** Default rate by age band, '
    'education level and income type, with counts. The dashed line is the 8.07% portfolio average. Age '
    'and education are the two strongest single-variable cuts in the dataset, and both are protected or '
    'protected-adjacent attributes — a fact with direct consequences for Chapter 37.]',

    '[FIG reports/figures_new/F21_ext_source_1_imputation.png | **New analysis.** What median imputation '
    'does to `EXT_SOURCE_1`. The observed distribution (left) is smooth and roughly symmetric. After '
    'filling 173,378 empty rows with the single median value 0.505 (right), **56% of the population sits '
    'on one spike**. This is why `EXT_SOURCE_1` shows a *positive* value-versus-SHAP correlation in '
    '§31.2 while its two siblings show strongly negative ones: the imputed spike breaks monotonicity.]',

    '### 14.5 What the EDA never asked',

    'Recorded as gaps, since a serious reader will notice their absence:',

    '- **No missingness-pattern analysis.** Whether missingness itself predicts default is never tested, '
    'even though 47 columns go missing together and `OWN_CAR_AGE` missingness is a perfect proxy for not '
    'owning a car. Missing-indicator features are a standard and cheap technique here and none were built.',
    '- **No interaction exploration.** `PolynomialFeatureCreator` exists in `src/` and was never used, so '
    'no interaction is examined beyond the three `EXT_SOURCE` aggregates.',
    '- **No temporal or vintage view** — impossible with this data (§12.4), but never noted as a limitation.',
    '- **No bivariate analysis of the engineered features** against the target before modelling. The '
    'correlations were computed *after* the features were built (notebook 02, cell 22), which is a '
    'sanity check rather than an exploration.',
    '- **No comparison of `application_train` against `application_test`** to check for distribution '
    'shift, despite both files being present.',

    '[PB]',

    '# Part IV — Data Preparation and Feature Engineering',

    '## 15. The preprocessing pipeline, step by step',

    'Everything in this chapter is implemented inline in `02_Preprocessing.ipynb`. The `src/` equivalents '
    'exist but are not used (Chapter 7). The execution order matters and is given exactly.',

    '[FIG reports/diagrams/D04_preprocessing_pipeline.png | The thirteen preprocessing steps in execution '
    'order, with the leakage points marked. Verified against the notebook cell by cell.]',

    '### Step 1 — Load',

    '[KV What :: `pd.read_csv(data/raw/home-credit-default-risk/application_train.csv)` → 307,511 × 122.]',
    '[KV Where :: notebook 02, cell 4 (after the failed `DataLoader` call of §7.2).]',
    '[KV Note :: the whole 505 MB frame is held in memory for the entire notebook; combined with the '
    '395,760-row SMOTE output later, this is the likely cause of the kernel crash recorded at the end '
    'of the notebook.]',

    '### Step 2 — Drop columns above 60% missing',

    '[KV What :: 17 columns removed, leaving 105.]',
    '[KV Which :: `COMMONAREA_{AVG,MODE,MEDI}`, `NONLIVINGAPARTMENTS_{AVG,MODE,MEDI}`, `FONDKAPREMONT_MODE`, '
    '`LIVINGAPARTMENTS_{AVG,MODE,MEDI}`, `FLOORSMIN_{AVG,MODE,MEDI}`, `YEARS_BUILD_{AVG,MODE,MEDI}`, '
    '`OWN_CAR_AGE`.]',
    '[KV Why :: threshold `MISSING_THRESHOLD = 60`, chosen without justification.]',
    '[KV Assessment :: **reasonable in aggregate, arbitrary at the boundary.** Sixteen of the seventeen are '
    'redundant building measurements and losing them costs nothing. The seventeenth, `OWN_CAR_AGE` at '
    '65.99%, is a genuine loss: its missingness is perfectly informative (it is empty exactly when the '
    'applicant owns no car) and it ranked sixth by significance in the project\'s own Mann-Whitney table. '
    'A missing-indicator plus imputation would have kept it. Meanwhile `EXT_SOURCE_1` at 56.38% survives '
    'purely because it falls the right side of an unjustified round number.]',

    '### Step 3 — Impute',

    '[KV What :: numeric columns → column median; categorical columns → mode, then `\'Unknown\'`.]',
    '[KV Detail :: the notebook contains this logic **twice**, in cells 9 and 10, with slightly different '
    'categorical handling (mode in cell 9, the literal `\'Unknown\'` in cell 10). Cell 9 runs first and '
    'fills everything, so cell 10 is a no-op — both cells print "Valeurs manquantes restantes: 0". This '
    'is duplicated code that happens to be harmless.]',
    '[KV Leakage :: **the medians are computed on all 307,511 rows.** Quantified in Chapter 18.]',
    '[KV Assessment :: median imputation is defensible for skewed financial data, and more robust than '
    'the mean here given the 117 million income outlier. It is also the crudest option available; the '
    'project\'s own `DataCleaner` docstring mentions KNN and MICE as alternatives and implements neither. '
    'The real cost is `EXT_SOURCE_1`, where a single constant is written into 56% of rows (figure above).]',

    '### Step 4 — The `DAYS_EMPLOYED` sentinel',

    '[KV What :: create `DAYS_EMPLOYED_ANOMALY = (DAYS_EMPLOYED == 365243)`; replace the sentinel with the '
    'median of the legitimate values (−1,648 days).]',
    '[KV Assessment :: **correct, and the best single decision in the preprocessing.** Rendered ineffective '
    'by redundancy — see §12.1.]',

    '### Step 5 — Absolute values of `DAYS_*`',

    '[KV What :: `df[col] = df[col].abs()` for `DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_REGISTRATION`, '
    '`DAYS_ID_PUBLISH`, `DAYS_LAST_PHONE_CHANGE`.]',
    '[KV Assessment :: harmless for tree models, which are invariant to monotone transformations, but it '
    '**inverts the sign of every subsequent interpretation**. After this step a larger `DAYS_BIRTH` means '
    'an older applicant, so the +0.078 correlation with the target measured on the raw data becomes '
    '−0.078 on the transformed data. §31.2 shows exactly this sign flip appearing in the SHAP '
    'directionality analysis, where `DAYS_BIRTH` reads "higher value → higher risk" on the raw-sign data '
    'and the opposite after transformation. Any reader comparing the EDA to the SHAP output without '
    'noticing this step will draw the wrong conclusion about age.]',
    '[KV Ordering hazard :: the `abs()` runs **after** the sentinel replacement, which is the correct '
    'order. Reversed, `abs(365243)` would still be 365243 and the median would be computed over a '
    'contaminated column.]',

    '### Step 6 — `XNA` replacement',

    '[KV What :: `\'XNA\'` → `\'Unknown\'` in `CODE_GENDER` (4 rows) and `ORGANIZATION_TYPE` (55,374 rows).]',
    '[KV Assessment :: correct. The 55,374 `ORGANIZATION_TYPE` rows are exactly the sentinel rows, so '
    'this creates the third copy of the "not employed" signal.]',

    '### Step 7 — Encoding by cardinality',

    '| Cardinality | Rule | Variables | Result |',
    '| --- | --- | --- | --- |',
    '| exactly 2 | `LabelEncoder` | `NAME_CONTRACT_TYPE`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY` | 0/1 |',
    '| 3 to 10 | `get_dummies(drop_first=True)` | `CODE_GENDER`, `NAME_TYPE_SUITE`, `NAME_INCOME_TYPE`, '
    '`NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS`, `NAME_HOUSING_TYPE`, `WEEKDAY_APPR_PROCESS_START`, '
    '`HOUSETYPE_MODE`, `WALLSMATERIAL_MODE`, `EMERGENCYSTATE_MODE` | +38 columns |',
    '| more than 10 | `LabelEncoder` | `OCCUPATION_TYPE` (19), `ORGANIZATION_TYPE` (58) | integer codes |',

    '[KV Result :: 105 → 144 columns.]',
    '[KV Assessment — the ordinal-encoding trap :: label-encoding `OCCUPATION_TYPE` and `ORGANIZATION_TYPE` '
    'imposes an **arbitrary alphabetical ordering** on unordered categories. `LabelEncoder` sorts '
    'alphabetically, so `Accountants`=0, `Cleaning staff`=1, … `Waiters/barmen staff`=18. A tree can '
    'recover any grouping through repeated splits, so the damage is bounded — but it takes more splits, '
    'the resulting importance is uninterpretable (`ORGANIZATION_TYPE` ranks 22nd with importance 131, and '
    'no one can say what that means), and a linear model would be badly misled by it. Target encoding or '
    'CatBoost\'s native categorical handling would have been strictly better, and both are implemented in '
    '`src/` and unused.]',
    '[KV Assessment — the ordinal information thrown away :: `NAME_EDUCATION_TYPE` **is** genuinely '
    'ordered (Lower secondary < Secondary < Incomplete higher < Higher < Academic degree) and its default '
    'rate is monotone in that order (10.93% → 8.94% → 8.48% → 5.36% → 1.83%). One-hot encoding discards '
    'that ordering and forces the model to rediscover it. An ordinal encoding here would have been both '
    'simpler and more powerful.]',
    '[KV Leakage :: the encoders are fitted on all 307,511 rows. Quantified in Chapter 18 — the audit '
    'verified that **no category present in the full data is absent from a 70% training draw**, so this '
    'particular leakage transfers no information.]',

    '### Step 8 — Feature engineering (Chapter 16)',
    '### Step 9 — Assemble `X`',

    '[KV What :: drop `TARGET` and `SK_ID_CURR`, replace ±∞ with `NaN`, fill with 0 → `X` is 307,511 × 153.]',
    '[KV Note :: the ±∞ values arise from the engineered ratios; every denominator carries a `+1` guard, '
    'so infinities should not occur, and the `fillna(0)` is defensive. Filling with 0 rather than a median '
    'is a minor inconsistency with step 3.]',

    '### Step 10 — Split',

    '[KV What :: `train_test_split(test_size=0.30, stratify=y, random_state=42)` then a 50/50 split of the '
    'remainder.]',
    '[KV Result :: train 215,257 (70.0%), validation 46,127 (15.0%), test 46,127 (15.0%). Default rate '
    '**8.07% in all three**, verified.]',
    '[KV Assessment :: correct execution of a random stratified split. The design limitation is that it is '
    '*random*: see §12.4 on the absence of an out-of-time split.]',

    '### Step 11 — Scaling',

    '[KV What :: `RobustScaler()` fitted on `X_train` only, applied to all three partitions.]',
    '[KV Assessment :: **correct and well chosen.** `RobustScaler` centres on the median and divides by '
    'the IQR, so the 117 million income outlier becomes a scaled value near 1,298 rather than distorting '
    'a mean and a standard deviation. Note that scaling is *irrelevant* to five of the six models — trees '
    'are invariant to monotone feature transformations — and matters only to logistic regression. It is '
    'applied uniformly anyway, which costs nothing but is worth understanding: the tree models\' results '
    'would be identical without it.]',

    '### Step 12 — SMOTE (Chapter 17)',
    '### Step 13 — Persist',

    '[KV What :: eight CSV files, `scaler.joblib`, `label_encoders.joblib`, `feature_names.json`.]',
    '[KV Assessment :: CSV is a poor choice for 0.77 GB of numeric data — Parquet would be roughly 5–10× '
    'smaller and preserve dtypes exactly. The notebook\'s own summary cell still prints '
    '*"X_train_scaled.parquet, X_val_scaled.parquet…"*, a leftover from an earlier version that used '
    'Parquet before switching to CSV (the writing cell carries the comment *"utilisation de CSV au lieu '
    'de parquet"*). **The final summary the reader sees names files that do not exist.**]',
    '[KV What is NOT saved :: the list of dropped columns, the imputation medians, the `+1` ratio '
    'definitions, the column order contract, or any object capable of applying steps 2 to 9 to a new row. '
    'Only the scaler and the encoders survive — the last two steps of a thirteen-step pipeline. This is '
    'the root cause of the inference gap in §31.2.]',

    '[PB]',

    '## 16. Feature engineering',

    'Twelve features are created: eleven in cell 20 and the anomaly flag in cell 12. This is the part of '
    'the project that most clearly reflects domain thinking, and it delivered.',

    '[TBL reports/tables/engineered_features_dictionary.csv | Every engineered feature with its exact '
    'definition, the cell that creates it, and the two importance measures the final model assigns it. | '
    '12 | feature,type,definition,lgbm_gain_importance,lgbm_rank,shap_mean_abs,shap_rank]',

    '### 16.1 The five financial ratios',

    '[EQ CREDIT_INCOME_RATIO = AMT_CREDIT / (AMT_INCOME_TOTAL + 1)]',
    'Loan size relative to annual income — the classic loan-to-income measure. Ranks 18th. Weak alone '
    '(correlation with target −0.008) but useful in combination.',

    '[EQ ANNUITY_INCOME_RATIO = AMT_ANNUITY / (AMT_INCOME_TOTAL + 1)]',
    'The debt-service-to-income ratio, and the most orthodox affordability measure in consumer lending. '
    'Ranks 14th by split count and 24th by SHAP.',

    '[EQ PAYMENT_RATE = AMT_ANNUITY / (AMT_CREDIT + 1)]',
    '**The single most-split feature in the model** (603 splits, rank 1) and second by SHAP. It is the '
    'instalment as a fraction of the principal, which is the inverse of the loan term: a high payment '
    'rate means a short loan. §31.2 confirms the direction — higher payment rate, lower risk — which '
    'makes sense, since short-tenor loans are both smaller commitments and typically extended to better '
    'customers.',

    '[EQ CREDIT_DURATION = AMT_CREDIT / (AMT_ANNUITY + 1)]',
    'The reciprocal of `PAYMENT_RATE`, and therefore almost perfectly redundant with it. Ranks 3rd by '
    'split count and 16th by SHAP — a large gap that is itself diagnostic: the model splits on it often '
    'because it is nearly a duplicate of the top feature, but those splits add little unique '
    'contribution. **This is the clearest example in the project of split-count importance being '
    'misleading, and it is why §30.2 recommends reading the SHAP ranking instead.**',

    '! **A definition conflict worth recording.** `src/feature_engineering.py` defines this quantity as '
    '`CREDIT_DURATION_YEARS = AMT_CREDIT / (AMT_ANNUITY * 12 + 1)` — dividing by twelve to express it in '
    'years, on the assumption that the annuity is monthly. The notebook omits the `* 12`. Because the '
    'notebook is what ran, **the shipped feature counts instalment periods, not years**, and the name '
    '`CREDIT_DURATION` is neutral enough that nothing signals the discrepancy. Anyone reading the module '
    'to understand the model will misinterpret the feature by a factor of twelve.',

    '[EQ EMPLOYED_LIFE_RATIO = DAYS_EMPLOYED / (DAYS_BIRTH + 1)]',
    'The share of the applicant\'s life spent in the current job — a normalised stability measure that is '
    'more comparable across ages than raw tenure. Ranks 17th by split count and 18th by SHAP, a rare case '
    'where the two rankings agree closely. A genuinely thoughtful feature.',

    '### 16.2 The three external-score aggregates',

    '[EQ EXT_SOURCE_MEAN = mean(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3)]',
    '**The most important feature in the model by SHAP** (mean |φ| = 0.4246, nearly three times the '
    'second-place feature) and fifth by split count. Averaging three noisy, partially missing bureau '
    'scores into one is the highest-value single line in the notebook.',

    '[EQ EXT_SOURCE_STD  ·  EXT_SOURCE_PROD]',
    'The standard deviation captures *disagreement* between bureaux — a meaningful signal in its own '
    'right, since inconsistent external assessments suggest an ambiguous file. It ranks 19th. The product '
    'is a multiplicative interaction and ranks 8th by split count and 4th by SHAP.',

    '> One caveat the project never states: all three aggregates are computed **after** median imputation, '
    'so for the 56% of applicants missing `EXT_SOURCE_1` the mean, standard deviation and product are all '
    'partly synthetic. In particular `EXT_SOURCE_STD` for those rows measures the disagreement between two '
    'real scores and one constant, which is not what the feature name promises. Computing the aggregates '
    'with `skipna=True` **before** imputation would have been more faithful, and would have made '
    '`EXT_SOURCE_STD` meaningful for the 44% of applicants who have all three.',

    '### 16.3 The remaining features',

    '[EQ AGE_YEARS = DAYS_BIRTH / 365]',
    'A pure rescaling of an existing column after the `abs()` step, so it is perfectly collinear with '
    '`DAYS_BIRTH`. It ranks 28th while `DAYS_BIRTH` ranks 2nd — the model uses both, splitting the same '
    'signal across two columns. Harmless, redundant.',

    '[EQ DOCUMENTS_PROVIDED_RATIO = sum(FLAG_DOCUMENT_2..21) / 20]',
    'Ranks 27th by split count but **17th by SHAP** — one of the larger disagreements in the table. Since '
    '`FLAG_DOCUMENT_3` fires on 71% of applicants and nine of the twenty flags fire on under 0.1%, this '
    'feature is very nearly `FLAG_DOCUMENT_3 / 20`.',

    '[EQ CHILDREN_RATIO = CNT_CHILDREN / (CNT_FAM_MEMBERS + 1)]',
    'Ranks 95th of 153. Nearly worthless, and mechanically redundant with two columns already present.',

    '[KV DAYS_EMPLOYED_ANOMALY :: rank 151 of 153, importance 0, SHAP 0.00000. Dead on arrival for the '
    'reasons in §12.1.]',

    '### 16.4 Did the feature engineering pay off?',

    'Yes, measurably. The audit computed the share of total model importance attributable to engineered '
    'features:',

    '| Measure | Engineered features | Raw columns |',
    '| --- | --- | --- |',
    '| Share of the feature count | 12 of 153 = **7.8%** | 141 = 92.2% |',
    '| Share of total LightGBM split importance | **28.7%** | 71.3% |',
    '| Features in the split-count top 5 | 3 (`PAYMENT_RATE` #1, `CREDIT_DURATION` #3, `EXT_SOURCE_MEAN` #5) | 2 |',
    '| Features in the SHAP top 5 | 3 (`EXT_SOURCE_MEAN` #1, `PAYMENT_RATE` #2, `EXT_SOURCE_PROD` #4) | 2 |',

    '> **Twelve lines of arithmetic produced 28.7% of the model\'s explanatory work.** That is the single '
    'strongest technical result in the project and it is worth stating plainly, because it is also the '
    'part a reader is most likely to undersell. The project itself notes only *"Le feature engineering a '
    'ajouté de la valeur!"* without quantifying it.',

    '[FIG reports/figures_new/F13_importance_gain_vs_shap.png | The two importance rankings side by side, '
    'with engineered features highlighted. They disagree sharply on which feature leads: split count says '
    '`PAYMENT_RATE`, SHAP says `EXT_SOURCE_MEAN` by a factor of nearly three. §30.2 explains why, '
    'and which one to believe.]',

    '### 16.5 What was left on the table',

    '- **All seven relational tables.** No bureau, instalment, previous-application or credit-card '
    'aggregate was built. This is the largest single omission in the project (§10.4).',
    '- **No missing-indicator features**, despite 24.4% overall missingness with a highly structured '
    'pattern.',
    '- **No interaction features beyond the `EXT_SOURCE` product**, despite `PolynomialFeatureCreator` '
    'sitting unused in `src/`.',
    '- **No binning, no weight of evidence, no information value** — the standard credit-risk toolkit.',
    '- **No feature selection.** All 153 features are kept. The project\'s own SHAP analysis concludes '
    'that **25 features carry 80% of the importance** and recommends reduction, and nothing was done '
    'with that finding.',

    '[PB]',

    '## 17. Class imbalance — what was tried, what was used, and what would have happened',

    '### 17.1 What the notebook actually did',

    'Cell 26 of `02_Preprocessing.ipynb` compares four resamplers on a 50,000-row sample. The output '
    'table is real and is reproduced here:',

    '| Technique | Rows out | Class 0 | Class 1 | Resulting ratio |',
    '| --- | --- | --- | --- | --- |',
    '| SMOTE | 91,954 | 45,977 | 45,977 | 1.000 |',
    '| ADASYN | 92,364 | 45,977 | 46,387 | 0.991 |',
    '| BorderlineSMOTE | 91,954 | 45,977 | 45,977 | 1.000 |',
    '| SMOTETomek | 90,766 | 45,383 | 45,383 | 1.000 |',

    '! **This table measures nothing.** It reports how many rows each algorithm produced — which is '
    'determined by their default `sampling_strategy=\'auto\'` and therefore known in advance without '
    'running anything. No model was fitted on any of the four outputs. No AUC, recall or precision was '
    'compared. The project\'s stated objective O3, *"evaluate the impact of resampling techniques on '
    'performance"*, is **not addressed by this cell or by any other**.',

    'Cell 32 then applies SMOTE for real, to the scaled training partition: 215,257 rows in, **395,760 '
    'rows out** (197,880 per class), written to `X_train_balanced.csv` (475 MB) and `y_train_balanced.csv`.',

    'Notebook 03, cell 4, loads both files and prints their shapes. **Neither is ever passed to a `fit` '
    'call.** Every one of the six models is trained on `X_train` — the unbalanced 215,257-row partition — '
    'with imbalance handled by class weighting instead.',

    '### 17.2 How imbalance was actually handled',

    '| Model | Mechanism | Effective positive weight |',
    '| --- | --- | --- |',
    '| Logistic Regression | `class_weight=\'balanced\'` | n/(2·n₁) = 6.19 |',
    '| Decision Tree | `class_weight=\'balanced\'` | 6.19 |',
    '| Random Forest | `class_weight=\'balanced\'` | 6.19 |',
    '| XGBoost | `scale_pos_weight = 11.387` | 11.39 |',
    '| LightGBM | `class_weight=\'balanced\'` | 6.19 |',
    '| CatBoost | `auto_class_weights=\'Balanced\'` | 6.19 |',

    '> **XGBoost is weighted differently from the other five**, and the project does not notice. '
    '`scale_pos_weight` multiplies the positive gradient by n₀/n₁ = 11.387, whereas `class_weight="balanced"` '
    'uses n/(2·n₁) = 6.194 — a factor of 1.84 apart. This is not an error (both are legitimate), but it '
    'means the six models are **not compared on equal footing at a fixed 0.50 threshold**, which is '
    'exactly how the comparison table presents them. It shows up directly in the results: XGBoost\'s '
    'recall at 0.50 is 0.641 against CatBoost\'s 0.681, a difference that is partly a weighting artefact '
    'rather than a difference in model quality. The AUC comparison is unaffected, since AUC ignores the '
    'threshold — one more reason the project was right to rank on AUC.',

    '### 17.3 New analysis: what SMOTE would have done',

    'The 475 MB SMOTE file was produced and abandoned. The audit tested whether abandoning it was the '
    'right call, by training the identical LightGBM configuration three ways on identical features '
    '(experiment E4).',

    '[TBL reports/tables/experiment_smote_vs_classweight.csv | **Experiment E4, new analysis.** Identical '
    'LightGBM hyper-parameters and identical features; only the training set and weighting differ. Scored '
    'on the same held-out test partition. | 3 | variant,n_train,fit_seconds,test_auc,test_pr_auc,brier,'
    'recall_at_050,precision_at_050]',

    '[FIG reports/figures_new/F15_experiments.png | **New analysis.** Left: experiment E2 — rebuilding the '
    'pipeline without pre-split leakage. Right: experiment E4 — SMOTE versus class weighting. Both are '
    'clean single-variable comparisons on the same test partition.]',

    'The verdict is unambiguous:',

    '- **Class weighting: test AUC 0.7711, PR-AUC 0.2531.**',
    '- **SMOTE-balanced training: test AUC 0.7565, PR-AUC 0.2311.** A loss of **0.0146 AUC** and 0.0220 '
    'PR-AUC, for 1.84× the training rows and 2.3× the fitting time.',
    '- Adding class weighting *on top of* the SMOTE set changes nothing at all, to sixteen decimal places — '
    'because after SMOTE the classes are exactly balanced, so the computed weights are both 1.0.',

    '> **Not using the SMOTE file was, accidentally, the correct decision.** The project produced 475 MB '
    'of synthetic data, loaded it, and then trained on something else — and the something else was better. '
    'This is a fortunate accident rather than a considered choice, and the report records it as both.',

    'The result is also unsurprising in context. SMOTE interpolates between minority-class neighbours in '
    'feature space. With 153 features, most of them one-hot dummies and label-encoded integers, linear '
    'interpolation produces points that are not valid applicants — an applicant who is 0.37 married, '
    '0.62 of a `WEEKDAY_APPR_PROCESS_START_TUESDAY`, and holds 0.4 of a document. Gradient-boosted trees '
    'with class weighting achieve the same decision-boundary shift without inventing impossible rows.',

    '[PB]',

    '## 18. Data leakage — a full assessment',

    'The audit brief asks for leakage considerations at every transformation. Rather than list risks '
    'abstractly, each was checked and, where present, measured.',

    '### 18.1 Leakage that is present',

    '| # | Where | Type | Verified |',
    '| --- | --- | --- | --- |',
    '| 1 | Step 2 — the >60% drop list is computed on all rows | selection leakage | yes |',
    '| 2 | Step 3 — imputation medians computed on all rows | statistic leakage | yes |',
    '| 3 | Step 4 — the `DAYS_EMPLOYED` replacement median computed on all rows | statistic leakage | yes |',
    '| 4 | Step 7 — `LabelEncoder` and `get_dummies` fitted on all rows | category leakage | yes |',

    'All four share one cause: **steps 2 through 9 run before the split at step 10.** In each case '
    'information from the validation and test partitions influences a transformation applied to the '
    'training partition.',

    '### 18.2 Leakage that is absent',

    '| Risk | Status | Evidence |',
    '| --- | --- | --- |',
    '| Scaler fitted on all data | **avoided** | `RobustScaler().fit(X_train)` only — notebook 02 cell 30 |',
    '| SMOTE applied before the split | **avoided** | applied to `X_train_scaled` only; the notebook '
    'explicitly comments *"appliqué UNIQUEMENT sur les données d\'entraînement … pour éviter toute fuite '
    'de données"* |',
    '| Target leakage into a feature | **absent** | `TARGET` dropped from `X`; no target encoding used |',
    '| Identifier leakage | **absent** | `SK_ID_CURR` dropped |',
    '| Duplicate rows spanning partitions | **absent** | 0 duplicate rows and 0 duplicate IDs in the source |',
    '| Test set used for model selection | **avoided** | selection is on validation AUC; the test set is '
    'touched once, at the end |',
    '| Post-outcome features | **unresolved** | the `EXT_SOURCE` provenance question of §12.3 |',

    '> The author clearly knew the leakage rule — the SMOTE cell says so in a comment, and the scaler is '
    'fitted correctly. The four violations are all in the earlier, less-discussed part of the pipeline, '
    'which is the common pattern: people learn "fit the scaler on train only" and generalise it no '
    'further.',

    '### 18.3 New analysis: experiment E1 — how much is actually leaked?',

    'For each of the 104 numeric columns the audit compared the median computed on the full frame with '
    'the median computed on a 70% stratified training draw.',

    '| Result | Value |',
    '| --- | --- |',
    '| Largest relative shift in any median | **0.917%** (`AMT_INCOME_TOTAL`: 147,150 → 148,500) |',
    '| Columns whose median shifts by more than 1% | **0 of 104** |',
    '| Second largest | 0.579% (`APARTMENTS_MEDI`) |',
    '| Categories present in the full data but absent from the training draw | **0, across all 16 '
    'categorical columns** |',

    '[TBL reports/tables/leakage_median_shift.csv | **Experiment E1, new analysis.** The ten numeric '
    'columns whose imputation median moves most between the full frame and a training-only fit. | 10 | '
    'column,median_full_data,median_train_only,rel_diff_pct,missing_pct]',

    'This is the expected result at n = 307,511: a median estimated from 215,257 rows is nearly identical '
    'to one estimated from 307,511. The leaked quantity is real but tiny.',

    '### 18.4 New analysis: experiment E2 — does removing the leakage change anything?',

    'E1 measures the leaked *information*; E2 measures its *effect*. The audit reimplemented the entire '
    'preprocessing pipeline from scratch, parameterised so that every statistic can be fitted either on '
    'the whole frame (the original behaviour) or on the training index only (leakage-free), then trained '
    'the identical LightGBM configuration on each.',

    '[TBL reports/tables/experiment_leakage_free_retrain.csv | **Experiment E2, new analysis.** The same '
    'pipeline and the same model, differing only in whether preprocessing statistics see the test data. | '
    '2 | variant,n_features,val_auc,test_auc,test_pr_auc,test_recall,test_precision,test_brier]',

    '| Metric | Original (leaky) | Leakage-free | Difference |',
    '| --- | --- | --- | --- |',
    '| Validation AUC | 0.76627 | 0.76605 | −0.00022 |',
    '| **Test AUC** | **0.77111** | **0.77034** | **−0.00077** |',
    '| Test PR-AUC | 0.25306 | 0.25221 | −0.00085 |',
    '| Test recall @ 0.50 | 0.67777 | 0.67669 | −0.00108 |',
    '| Test Brier | 0.18381 | 0.18396 | +0.00015 |',

    '> **The leakage inflates the reported test AUC by 0.00077** — roughly one twentieth of the width of '
    'the metric\'s own 95% confidence interval (±0.0075). It is real, it is in the direction theory '
    'predicts, and it is far too small to matter for any conclusion in this project.',

    '**Two things follow, and they should not be collapsed into one.** Methodologically, the pipeline '
    'is wrong and would be flagged in any review: the correct construction is a scikit-learn `Pipeline` '
    'or `ColumnTransformer` fitted inside the split, which also happens to be the construction that '
    'solves the inference problem of Chapter 33. Practically, **the reported 0.7711 is honest** — nobody '
    'is being misled about model quality by four decimal places in the fifth digit. The finding is rated '
    'Medium severity in Chapter 40 for exactly this reason: it is a process defect, not a results defect.',

    '### 18.5 The reproducibility result hidden inside E2',

    'E2 required an independent reimplementation of notebooks 02 and 03 — written from the specification '
    'in this report, not by copying cells. In its "original" configuration it produced a test ROC-AUC of '
    '**0.77111**, against the shipped `test_metrics.csv` value of **0.7711093656…**',

    '> Two independently written implementations of the same specification, run five months apart on '
    'different library versions, agreeing to five decimal places. **The pipeline is deterministic, the '
    'seeding is effective, and the published number is real.** This is the strongest single piece of '
    'evidence in the report that the project\'s results can be trusted, and it is worth weighing against '
    'the long list of process defects that follows.',
]
