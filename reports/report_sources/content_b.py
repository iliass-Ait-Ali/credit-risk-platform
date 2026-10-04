# -*- coding: utf-8 -*-
"""Report content, part B: code architecture, execution forensics, and Part III (data)."""

BLOCKS = [
    '## 7. Code architecture: the two parallel implementations',

    'The most structurally important fact about this repository is that it contains **two independent '
    'implementations of the same pipeline**, and only one of them runs. Understanding this is a '
    'precondition for reading any of the code.',

    '### 7.1 The notebooks — the implementation that produced every result',

    '[TBL reports/tables/notebook_inventory.csv | Notebook inventory. All four notebooks were opened, '
    'every cell read, and every stored output extracted for this audit. | 6 | notebook,size_MB,cells,'
    'code_cells,markdown_cells,code_lines,cells_with_stored_error,embedded_images]',

    'Notebook 01 is 5.12 MB and notebook 04 is 3.08 MB because both carry base64-encoded PNG output — '
    'notebook 04 contains a single 2.2 MB scatter plot of 46,127 points. The four notebooks together '
    'contain 76 code cells, 2,994 lines of code and 31 embedded images, and four cells that stored an '
    'error output.',

    '### 7.2 The `src/` package — the implementation that never ran',

    '[TBL reports/tables/python_code_inventory.csv | Static analysis of every Python file outside the '
    'notebooks, via the `ast` module. Docstring coverage is complete in every module. | 10 | file,'
    'total_lines,classes,functions_methods,documented,has_main_guard,prints_emoji]',

    'The package is genuinely well-formed as code. Five modules, 28 classes, 49 functions and methods, '
    'a docstring on every single one, a factory pattern for model construction, static methods throughout, '
    'consistent Google-style parameter documentation and a `__main__` guard in each file. Judged as a '
    'code sample it is competent work.',

    'It is also never executed. The audit established this two ways.',

    '**Static evidence.** Notebooks 02 and 03 import from `src`, so a naive reading suggests they use it. '
    'Counting every occurrence of every exported class name across all four notebooks gives:',

    '| Class | Occurrences in notebooks | Interpretation |',
    '| --- | --- | --- |',
    '| `DataLoader` | 3 (nb 02) | 1 import + 2 references inside one `try` block |',
    '| `DataCleaner`, `DataSplitter`, `DataScaler`, `FeatureEngineeringPipeline`, `FinancialFeatures` | '
    '1 each (nb 02) | the import line only |',
    '| `ModelFactory`, `ModelTrainer`, `ModelSaver`, `ModelEvaluator`, `ModelComparison` | 1 each (nb 03) | '
    'the import line only |',
    '| all 17 remaining classes | 0 | never named outside `src/` |',

    'Every one of those single occurrences *is* the import statement. Notebook 02 re-implements imputation, '
    'anomaly handling, encoding, feature engineering, splitting and scaling inline; notebook 03 constructs '
    '`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `xgb.XGBClassifier`, '
    '`lgb.LGBMClassifier` and `CatBoostClassifier` directly rather than through `ModelFactory`, and calls '
    '`joblib.dump` directly rather than through `ModelSaver`.',

    '**Runtime evidence.** The one place a `src` object is genuinely invoked is notebook 02, cell 4:',

    '[CODE]try:\n'
    '    loader = DataLoader(str(DATA_PATH))\n'
    '    df = loader.load_application_train()          # <- this method does not exist\n'
    'except:\n'
    '    df = pd.read_csv(DATA_PATH / \'home-credit-default-risk\' / \'application_train.csv\')[/CODE]',

    '! `DataLoader` defines `load_application_data(train=True)` and `load_bureau_data()`. There is no '
    '`load_application_train`. The call raises `AttributeError`, the bare `except` swallows it silently, '
    'and the fallback `pd.read_csv` supplies the data. **The only invocation of the `src` package in the '
    'entire project is a call to a method that does not exist.** Verified by direct invocation during this '
    'audit — see the smoke-test results below.',

    '### 7.3 `config.py` — a third parallel definition',

    '`config.py` is 226 lines defining paths, thresholds, split proportions, a `MODEL_PARAMS` dictionary '
    'for six algorithms, a `HYPERPARAMETER_GRID`, evaluation settings, a colour palette and SHAP settings. '
    'The audit searched every notebook and module for `import config`, `from config`, `MODEL_PARAMS` and '
    '`RANDOM_STATE` sourced from it. **No file imports `config.py`.** Each notebook defines its own '
    '`RANDOM_STATE = 42` and its own paths.',

    'Because it is never loaded, `config.py`\'s parameters silently diverge from the ones actually used. '
    'The differences are small but real, and they are exactly the kind of thing that makes a reader '
    'quote the wrong number:',

    '| Parameter | `config.py` says | The notebook actually used | Same? |',
    '| --- | --- | --- | --- |',
    '| Decision tree `min_samples_split` | 20 | 20 | yes |',
    '| Decision tree `min_samples_leaf` | 10 | 10 | yes |',
    '| Random forest `min_samples_split` | 10 | 10 | yes |',
    '| Random forest `min_samples_leaf` | 5 | 5 | yes |',
    '| XGBoost `eval_metric` | `auc` | `auc` | yes |',
    '| XGBoost imbalance handling | not specified | `scale_pos_weight = 11.387` | config is silent |',
    '| LightGBM `num_leaves` | not specified | 31 (library default) | config is silent |',
    '| CatBoost `auto_class_weights` | `Balanced` | `Balanced` | yes |',
    '| Split proportions | 70 / 15 / 15 | 70 / 15 / 15 | yes |',
    '| CV folds | 5 | 3 for the tuning search, 5 for the partial CV | no |',
    '| `MISSING_THRESHOLD` | 60 | 60 | yes |',

    'The values mostly agree — which is what makes the file dangerous rather than merely useless. A reader '
    'who cites `config.py` will be right most of the time and wrong on cross-validation folds and imbalance '
    'handling, with nothing to warn them.',

    'It is worth noting separately that `src/modeling.py` — which *is* the file a reader would consult for '
    'hyper-parameters — carries **different defaults again** from both `config.py` and the notebook: '
    '`BaselineModels.decision_tree` uses `min_samples_split=100, min_samples_leaf=50`, and '
    '`EnsembleModels.random_forest` uses `n_estimators=100, min_samples_split=50, min_samples_leaf=20`. '
    'Three files, three sets of hyper-parameters, one of which was used. **Appendix C records the values '
    'actually baked into the saved model artefacts, which is the only authoritative source.**',

    '### 7.4 Runtime smoke test of every public function in `src/`',

    'Rather than judge the package by reading it, the audit called all of it. '
    '`reports/report_sources/audit_06_module_smoketest.py` exercises every class and public method in the '
    'five modules against a real 20,000-row sample of `application_train.csv`.',

    '[KV Result :: **44 of 46 checks passed; 2 failed.**]',

    '**Failure 1 — the missing method.** `DataLoader.load_application_train()` raises '
    '`AttributeError: \'DataLoader\' object has no attribute \'load_application_train\'`, confirming the '
    'static reading in §7.2.',

    '**Failure 2 — the documented end-to-end pipeline is broken.** `README.md`, `PROJECT_SUMMARY.md` and '
    '`examples.py` (Example 1) all present the same five-line recipe: clean → encode → '
    '`FeatureEngineeringPipeline.apply_all_transformations` → split → scale → fit. Executed verbatim, it '
    'fails:',

    '[CODE]ValueError: could not convert string to float: \'25-35\'[/CODE]',

    'The cause is `FinancialFeatures.create_age_features`, which emits `AGE_GROUP` as a pandas '
    '`Categorical` of string labels (`\'<25\'`, `\'25-35\'`, …). Nothing downstream drops or encodes it, '
    'so `StandardScaler` chokes on it. The smoke test confirms the pipeline returns a frame with '
    '`{float64: 86, int64: 42, object: 16, category: 1}` — that lone `category` column is the defect. '
    '**The documented usage example of this project has never been run successfully.**',

    '**A third, environmental defect** surfaced during the same test and is worth recording because it '
    'affects anyone piping output to a file on Windows. Every `src` module prints emoji status messages '
    '(`✅`, `❌`, `⚠️`). When stdout is not UTF-8 — the Windows console default, and what happens on any '
    'redirect or CI capture — every one of those calls raises:',

    '[CODE]UnicodeEncodeError: \'charmap\' codec can\'t encode character \'\\u2705\'\n'
    '                     in position 0: character maps to <undefined>[/CODE]',

    'The audit\'s first smoke-test run failed on six consecutive checks for this reason alone; the log is '
    'preserved as `reports/logs/audit_06_smoketest_cp1252_FAILURE.log`. The workaround is '
    '`PYTHONIOENCODING=utf-8`. The proper fix is that library code should not print at all.',

    '[TBL reports/tables/src_module_smoketest.csv | Complete smoke-test results for every class and public '
    'method in `src/`, run against 20,000 real rows. | 46 | item,status]',

    '### 7.5 `examples.py`',

    '457 lines, six demonstration functions, and an `input()` prompt at the bottom that makes the file '
    'unrunnable in any automated context. Assessed against the smoke-test findings:',

    '| Function | Status | Reason |',
    '| --- | --- | --- |',
    '| `exemple_pipeline_complet` | **broken** | contains the `AGE_GROUP` defect of §7.4 |',
    '| `exemple_comparaison_modeles` | plausible | avoids the feature-engineering pipeline; would be slow '
    '(five models on the full frame) but should run |',
    '| `exemple_feature_engineering` | **wasteful, works** | calls `loader.load_application_data()` three '
    'more times at the end to compute a column difference — four full 166 MB reads of the same file |',
    '| `exemple_resampling` | plausible but very slow | runs NearMiss and SMOTETomek on 245,000 rows |',
    '| `exemple_interpretabilite` | **broken** | uses the same feature-engineering pipeline |',
    '| `exemple_sauvegarde_modele` | works | verified in principle by the `ModelSaver` smoke test, which '
    'passed |',

    'Note also that `ModelSaver.save_model` writes `{name}.pkl` while every model in `models/` is a '
    '`.joblib` — further confirmation that the saved artefacts did not come from this code path.',

    '### 7.6 Verdict on the architecture',

    '> The `src/` package is best understood as **an aspiration recorded in code**. It documents how the '
    'author intended the pipeline to be organised — loaders, cleaners, splitters, scalers, a model factory, '
    'an evaluator — and it is the part of the repository that would most impress a reader skimming for '
    'software-engineering signal. It is also the part that contributed nothing to any result, contains at '
    'least three defects that a single execution would have caught, and disagrees with the working pipeline '
    'on hyper-parameters, split ratios and at least one feature definition. **Any reader must be told which '
    'implementation they are looking at**, which is why every source citation in this report names either a '
    'notebook cell or a module explicitly.',

    '[PB]',

    '## 8. Artefact provenance',

    'Before any result can be trusted, it must be attributable to the cell that produced it. The audit '
    'traced every file in `reports/` and `models/` back to its producing cell.',

    '[FIG reports/diagrams/D07_artifact_provenance.png | Artefact provenance. Every output file was traced '
    'to the notebook cell that writes it. Two figures on disk have no producing cell in any current '
    'notebook, and one figure the notebook attempts to write was never produced.]',

    '### 8.1 The orphaned figures',

    '`reports/figures/` contains `shap_waterfall_examples.png` (270 KB) and `shap_force_high_risk.png` '
    '(85 KB). The audit searched all 76 code cells for both filenames and found neither. Notebook 04 '
    'contains one completely empty code cell (cell 15) at exactly the position where a force plot would '
    'have gone, and cell 22 opens with the comment *"Decision Plot … (remplace le Force Plot illisible)"* '
    '— "replaces the unreadable force plot". These two PNGs are **fossils of a previous revision of '
    'notebook 04**, left on disk when the cells that made them were replaced.',

    '### 8.2 The missing figure',

    'The EDA notebook numbers its figures 01 through 11. `reports/figures/` contains 01–09 and 11. '
    'Figure 10 — `10_ext_source_analysis.png` — is missing, and the notebook records exactly why: the '
    'cell that would have written it printed `⚠️ Aucune variable EXT_SOURCE trouvée` ("no EXT_SOURCE '
    'variable found") and skipped the save. That message is impossible against the real dataset, which '
    'has three `EXT_SOURCE` columns. It is the smoking gun for the execution-state problem documented '
    'in the next chapter.',

    '### 8.3 Model identity',

    'MD5 hashing of all seven model files establishes that `best_model.joblib` and `lightgbm.joblib` are '
    '**byte-identical** (`5719fef90a8d…`, 1,082,100 bytes each). This is expected — notebook 03 saves the '
    'winner and then saves all six models in a loop — but it is worth confirming rather than assuming, '
    'because it means the "best model" carries no extra fitting, calibration or refit on the combined '
    'train+validation data. **The shipped production candidate is exactly the model that was fitted on '
    '215,257 rows and never touched again.**',

    '[TBL reports/tables/model_hyperparameters.csv | The seven saved model artefacts with their sizes, '
    'input dimensionality and the hyper-parameters actually baked into them. Extracted by loading each '
    'file and calling `get_params()`. | 8 | artifact,class,size_kb,n_features_in_,key_params]',

    '[PB]',

    '## 9. Notebook execution-state forensics',

    'The audit brief asks whether documentation and code disagree. In this repository the sharper question '
    'is whether the *notebooks* agree with themselves. They do not.',

    '[FIG reports/diagrams/D08_execution_forensics.png | Execution-state forensics across the four '
    'notebooks. Execution counters and stored output values establish that three of the four contain '
    'results from more than one session.]',

    '### 9.1 The synthetic-data contamination in `01_EDA.ipynb`',

    'This is the most serious of the forensic findings, because it means part of the project\'s own EDA '
    'describes data that does not exist.',

    'Cell 4 of the EDA notebook loads the real file inside a `try`, and on `FileNotFoundError` builds a '
    '**1,000-row synthetic replacement**:',

    '[CODE]df = pd.DataFrame({\n'
    '    \'SK_ID_CURR\': range(1, 1001),\n'
    '    \'TARGET\': np.random.choice([0, 1], size=1000, p=[0.92, 0.08]),\n'
    '    \'CODE_GENDER\': np.random.choice([\'M\', \'F\'], size=1000),\n'
    '    \'AMT_INCOME_TOTAL\': np.random.normal(180000, 50000, 1000),\n'
    '    \'DAYS_BIRTH\': -np.random.randint(7000, 25000, 1000),\n'
    '    \'DAYS_EMPLOYED\': -np.random.randint(0, 15000, 1000)})[/CODE]',

    'The cell\'s stored output shows the real branch succeeded — "307,511 lignes × 122 colonnes". But '
    'three later cells contain output that is **arithmetically impossible** against the real data and '
    '**exactly consistent** with the synthetic frame:',

    '| Cell | Stored output | Real data says | Synthetic frame says |',
    '| --- | --- | --- | --- |',
    '| 23 | "no strong multicollinearity (\\|r\\| > 0.8)"; figure shows 4 variables | 4 qualifying pairs '
    'in that exact slice, incl. r = 0.987 | only 4 numeric columns exist, none collinear ✔ |',
    '| 27 | `DAYS_EMPLOYED` min −14974, max −2, median −7328.5 | min −17912, **max 365243** | '
    '`-randint(0, 15000)` → min ≈ −14974, max ≈ −2 ✔ |',
    '| 27 | "Valeur 365243 (anomalie probable): **0** (0.0%)" | 55,374 rows (18.0%) | 0, the sentinel is '
    'not generated ✔ |',
    '| 27 | default rate 7.90% | 8.07% | `p=[0.92, 0.08]` on n=1000 ✔ |',
    '| 29 | "⚠️ Aucune variable EXT_SOURCE trouvée" | three such columns exist | the synthetic frame has '
    'nine columns, none of them `EXT_SOURCE` ✔ |',
    '| 31 | plotly cells produce no output at all | 5,000-point scatter expected | consistent with a '
    'session where rendering failed |',

    '! **Consequence.** `reports/figures/09_days_employed_anomaly.png` — the figure the project uses to '
    'illustrate the `DAYS_EMPLOYED` anomaly — was rendered from **1,000 rows of random noise**, not from '
    'the 307,511-row dataset. The figure is titled "Distribution Originale" and "Sans Anomalie (365243)" '
    'but the anomaly it claims to remove was never present in the frame it plotted. This figure should '
    'not be shown to anyone. Chapter 14 replaces it with a correct version.',

    '**The contamination reaches one cell earlier than the printed text alone reveals.** Cell 23 — the '
    'correlation analysis — concludes *"✅ Aucune multicolinéarité forte détectée (|r| > 0.8)"*. The audit '
    'replicated that cell\'s exact logic (`numerical_cols[:20]` plus `TARGET`) against the real data and '
    'found **four qualifying pairs**: `AMT_CREDIT`~`AMT_GOODS_PRICE` (r = 0.987), '
    '`DAYS_EMPLOYED`~`FLAG_EMP_PHONE` (r = −0.9998), `REGION_RATING_CLIENT`~`REGION_RATING_CLIENT_W_CITY` '
    '(r = 0.951) and `CNT_CHILDREN`~`CNT_FAM_MEMBERS` (r = 0.879). The printed conclusion is therefore '
    'impossible on the real data. Visual inspection of the figure the cell saved settles it: '
    '`08_correlation_analysis.png` is titled "Matrice de Corrélation (Top 20 Variables)" and displays '
    '**four** variables — `TARGET`, `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY` — which are precisely '
    'the numeric columns of the synthetic frame. Its companion bar chart shows each of the three '
    'predictors **twice**, an artefact of `pd.concat([top_pos.head(15), top_neg.tail(15)])` applied to a '
    'three-element series.',

    '! **Two of the project\'s eleven EDA figures — number 08 and number 09 — are plots of random noise.** '
    'Both carry captions describing the real dataset. Neither is reliable and neither should be presented. '
    'Figures 01 to 07 and 11 were checked against their embedded axis values and are genuine.',

    'Cells 33, 35 and 37, further down the same notebook, are back on the real data — age-band default '
    'rates for 307,511 clients, and an `eda_config.json` recording 307,511 rows. So the notebook contains, '
    'in file order, real output → synthetic output → real output. **At least two sessions are interleaved '
    'in one file**, and the notebook was saved without clearing either.',

    'One further inconsistency corroborates the multi-session reading. `eda_config.json` records '
    '`n_cols: 125` and `numerical_cols: 104`, but cell 8 of the same notebook prints "Variables numériques: '
    '105". The 125 is explained — cells 33 and 27 add `AGE_YEARS`, `AGE_GROUP` and `INCOME_GROUP` to the '
    'frame in place — but a variable computed once and reported differently later is only possible across '
    'a re-execution.',

    '### 9.2 Execution counters',

    '| Notebook | Counters | Reading |',
    '| --- | --- | --- |',
    '| `01_EDA` | all `None` | counters were cleared, or the notebook was saved from a restarted kernel; '
    'output was retained |',
    '| `02_Preprocessing` | `None, 57, 58, 59, 41, 60, 61, 62, 63, 64, 65, 66, 67, 50, 68, 69, 70, None, 72` | '
    'monotone except **cell 9 = 41** and **cell 26 = 50**, which are stale results from an earlier run left '
    'in place; counter 71 is missing entirely; cell 34 — the cell that writes 0.77 GB — has **no counter at '
    'all yet has stored output** |',
    '| `03_Modeling` | `None, 2, 3, 4, 5, 6, 7, 8, 9, 10, None × 12` | cells 2–10 are one clean run; '
    'everything from the tuning cell onward has no counter but does have output, i.e. a later session |',
    '| `04_SHAP_Interpretability` | `None, 2, …, 15` contiguous | the only internally consistent notebook |',

    '### 9.3 The training-time contradiction in `03_Modeling.ipynb`',

    'Cell 15 reports LightGBM training in **7.23 seconds**. The results table printed by cell 29 of the '
    'same notebook reports **5.2749 seconds** for the same model. Both cannot describe one fit. The same '
    'divergence appears for logistic regression (35.31 s in cell 7 versus 35.98 s in the table) and '
    'Random Forest (30.36 s versus 24.59 s). The metrics themselves agree exactly across both '
    'presentations, so the *model* is stable across those runs — only the wall-clock timings differ. '
    'Timings quoted from this notebook should be treated as indicative only.',

    '### 9.4 Stored errors',

    'Four cells carry error output. Two are Jupyter "The Kernel crashed while executing code" markers — '
    'at the end of notebook 02 (right after the 0.77 GB write) and at the end of notebook 03 (right after '
    'saving 88 MB of models), both consistent with memory exhaustion. One is at the top of notebook 01. '
    'The fourth is the substantive failure analysed in Chapter 22: the `ValueError` that terminated the '
    'hyper-parameter search.',

    '### 9.5 What this means for the results',

    '> The stored notebook outputs **cannot all be true simultaneously**, so this report does not rely on '
    'them. Every headline number quoted here was recomputed from the artefacts on disk — the `.joblib` '
    'model files and the `X_*_scaled.csv` partitions — which are internally consistent and which '
    'reproduced the recorded metrics exactly. Where a notebook output is quoted (training times, the '
    'tuning traceback, the resampler comparison), it is labelled as a notebook output and its reliability '
    'is stated.',

    '[PB]',

    '# Part III — The Data',

    '## 10. Dataset origin and provenance',

    '### 10.1 Identification',

    'The dataset is the **Kaggle "Home Credit Default Risk" competition dataset**. This is not an '
    'inference from the folder name; five independent lines of evidence converge:',

    '1. **The folder and file names match the competition exactly** — `application_train.csv`, '
    '`application_test.csv`, `bureau.csv`, `bureau_balance.csv`, `credit_card_balance.csv`, '
    '`installments_payments.csv`, `POS_CASH_balance.csv`, `previous_application.csv`, '
    '`sample_submission.csv`, `HomeCredit_columns_description.csv`.',
    '2. **The row counts match the published competition figures**: 307,511 training rows and 48,744 test '
    'rows, verified by direct line count.',
    '3. **`HomeCredit_columns_description.csv` ships with the data** — 219 rows of official column '
    'documentation covering all seven relational tables, including the `TARGET` definition quoted in §2.2.',
    '4. **The column vocabulary is Home Credit\'s own**: `SK_ID_CURR`, `SK_ID_BUREAU`, `SK_ID_PREV`, '
    '`NAME_CONTRACT_TYPE`, `FONDKAPREMONT_MODE`, `WALLSMATERIAL_MODE`, `AMT_REQ_CREDIT_BUREAU_*`. '
    '`FONDKAPREMONT` in particular is a transliterated Russian/Kazakh term for a building-maintenance '
    'fund — a fingerprint of this specific dataset.',
    '5. **Four documents cite the source URL** `https://www.kaggle.com/c/home-credit-default-risk/data`.',

    '### 10.2 Provenance of the copy on disk',

    '`data/home-credit-default-risk.zip` is 688 MB and every entry inside it carries a timestamp of '
    '**11 December 2019**. The extracted `data/raw/home-credit-default-risk/` folder matches those entries '
    'file-for-file and size-for-size. The archive is therefore the original download, retained after '
    'extraction — costing 688 MB, 17% of the repository, for no benefit.',

    '### 10.3 Licensing and privacy — stated as an open question',

    'Kaggle competition data carries competition-specific terms, typically restricting use to the '
    'competition and to non-commercial research. **The repository contains no licence file, no terms '
    'reference and no data-usage statement.** `README.md` says only *"Ce projet est à des fins éducatives"* '
    '— this project is for educational purposes. Whether that satisfies the competition terms is **not '
    'verifiable from available repository evidence** and would need checking before any redistribution. '
    'The data is anonymised at source (integer surrogate keys, day offsets rather than dates), which '
    'reduces but does not eliminate the concern — see Chapter 40.',

    '### 10.4 The relational schema the project chose not to use',

    'The competition data is a star schema. `application_train` is the fact table, keyed on `SK_ID_CURR`; '
    'six satellite tables describe the applicant\'s history.',

    '| Table | Rows (verified) | Columns | Size | Grain | Used? |',
    '| --- | --- | --- | --- | --- | --- |',
    '| `application_train.csv` | 307,511 | 122 | 166 MB | one row per application | **YES** |',
    '| `application_test.csv` | 48,744 | 121 | 27 MB | one row per application (unlabelled) | no |',
    '| `bureau.csv` | 1,716,428 | 17 | 170 MB | one row per prior credit at another institution | no |',
    '| `bureau_balance.csv` | 27,299,925 | 3 | 376 MB | one row per bureau credit per month | no |',
    '| `previous_application.csv` | 1,670,214 | 37 | 405 MB | one row per prior Home Credit application | no |',
    '| `POS_CASH_balance.csv` | 10,001,358 | 8 | 393 MB | one row per prior loan per month | no |',
    '| `credit_card_balance.csv` | 3,840,312 | 23 | 425 MB | one row per prior card per month | no |',
    '| `installments_payments.csv` | 13,605,401 | 8 | 723 MB | one row per instalment payment | no |',
    '| `sample_submission.csv` | 48,744 | 2 | 0.5 MB | submission template | no |',
    '| `HomeCredit_columns_description.csv` | 219 | 5 | 37 KB | data dictionary | read by this audit only |',

    '> **58.5 million rows of behavioural history sit unused in this repository.** In the published '
    'literature on this competition, aggregating the bureau and instalment tables is the single largest '
    'source of lift — the difference between an application-only model in the 0.75–0.78 AUC range and a '
    'full-feature model in the 0.79–0.80 range. The project ships the data, documents it in '
    '`FICHIERS_A_PARTAGER.md`, marks most of it "optionnel", and never joins any of it. `DataLoader` even '
    'has a `load_bureau_data()` method — written, documented, and never called. This is recorded as '
    'limitation L-02 and as roadmap phase 3.',

    '[FIG reports/diagrams/D03_data_pipeline.png | The data pipeline as implemented. One table in, seven '
    'ignored, and one 475 MB derived file produced and abandoned.]',

    '[PB]',

    '## 11. Dataset statistics — independently verified',

    'Every figure in this chapter was computed by `reports/report_sources/audit_01_dataset.py`, reading '
    '`application_train.csv` directly. Nothing is copied from the notebooks.',

    '### 11.1 Shape and integrity',

    '| Property | Value | Note |',
    '| --- | --- | --- |',
    '| Rows | **307,511** | matches the README claim |',
    '| Columns | **122** | 65 float64, 41 int64, 16 object |',
    '| In-memory size | **504.99 MB** | with `deep=True` string accounting |',
    '| Duplicate rows | **0** | full-row duplication check |',
    '| Duplicate `SK_ID_CURR` | **0** | the key is genuinely unique |',
    '| Columns with any missing value | **67 of 122** (54.9%) | |',
    '| Total missing cells | **9,152,465** | |',
    '| Overall missingness | **24.396%** of all cells | close to one cell in four |',
    '| Columns > 50% missing | **41** | |',
    '| Columns > 60% missing | **17** | the project\'s drop threshold |',

    '### 11.2 The target',

    '| Class | Count | Share |',
    '| --- | --- | --- |',
    '| 0 — no payment difficulty | 282,686 | 91.927% |',
    '| 1 — payment difficulty | 24,825 | **8.073%** |',
    '| Imbalance ratio | 11.387 : 1 | |',

    '[FIGW reports/figures_new/F01_target_distribution.png | 6.2 | Target distribution. Roughly one '
    'applicant in twelve is flagged. This is moderate imbalance by credit-risk standards — fraud problems '
    'routinely run at 0.1% — but it is severe enough that accuracy becomes useless as a metric: predicting '
    '"nobody defaults" scores 91.9%. **New analysis for this report.**]',

    '> **Why the imbalance ratio is the most important number in this chapter.** It sets the no-skill '
    'baseline for precision (0.0807), it explains why the average-precision values in Chapter 24 look low '
    'when the AUC values look respectable, and it is the reason every model in the project uses class '
    'weighting — which in turn is the reason the output is not a calibrated probability (Chapter 26). '
    'Almost every downstream design decision traces back to this one ratio.',

    '### 11.3 Missingness structure',

    '[FIG reports/figures_new/F02_missingness.png | Missingness landscape. The left panel shows the 22 '
    'most incomplete columns against the project\'s 60% drop threshold; the right shows the distribution '
    'across all 67 affected columns. Note how many columns cluster in the 50–60% band, just below the '
    'threshold — they survive and are median-imputed. **New analysis for this report.**]',

    'The missingness is highly structured, not random, and the structure matters:',

    '- **A single block dominates.** Forty-seven of the 67 incomplete columns describe the applicant\'s '
    'building: `APARTMENTS_*`, `BASEMENTAREA_*`, `COMMONAREA_*`, `ELEVATORS_*`, `ENTRANCES_*`, '
    '`FLOORSMAX/MIN_*`, `LANDAREA_*`, `LIVINGAPARTMENTS_*`, `LIVINGAREA_*`, `NONLIVINGAPARTMENTS_*`, '
    '`NONLIVINGAREA_*`, `YEARS_BUILD_*`, `TOTALAREA_MODE`, plus `HOUSETYPE_MODE`, `WALLSMATERIAL_MODE`, '
    '`FONDKAPREMONT_MODE` and `EMERGENCYSTATE_MODE`. Each exists in three statistical flavours — `_AVG`, '
    '`_MODE`, `_MEDI` — with near-identical missingness, and they are missing together: this is one '
    'unavailable data source, not 47 independent gaps.',
    '- **`OWN_CAR_AGE` is 65.99% missing and the missingness is meaningful** — verified: all 202,924 rows '
    'with `FLAG_OWN_CAR = N` are empty, and only 5 of the 104,587 rows with `FLAG_OWN_CAR = Y` are. It was '
    'dropped by the 60% rule, discarding a perfectly interpretable variable '
    'whose gap encodes information. It also ranks sixth in the project\'s own Mann-Whitney significance '
    'table before being dropped.',
    '- **`EXT_SOURCE_1` is 56.38% missing and survives**, because 56.38 < 60. It is then filled with a '
    'single constant for more than half the population. §14.4 shows the visible distortion this '
    'creates in the SHAP dependence structure.',
    '- **Two columns have trivial gaps that still matter**: `AMT_ANNUITY` has 12 missing values and '
    '`CNT_FAM_MEMBERS` has 2. Both feed engineered ratios, so both are silently median-filled before '
    'those ratios are computed.',

    '[TBL reports/evidence/app_train_missing_profile.csv | The 25 most incomplete columns with dtype, '
    'count, percentage and cardinality. The complete 122-row profile is in Appendix B. | 25 | column,dtype,'
    'missing,missing_pct,nunique]',

    '### 11.4 Distributions and outliers',

    '| Variable | Min | Median | Mean | Max | Skew | Comment |',
    '| --- | --- | --- | --- | --- | --- | --- |',
    '| `AMT_INCOME_TOTAL` | 25,650 | 147,150 | 168,798 | **117,000,000** | **391.6** | one applicant '
    'reports income 795× the median; 99th percentile is 472,500 |',
    '| `AMT_CREDIT` | 45,000 | 513,531 | — | 4,050,000 | 1.23 | reasonable |',
    '| `AMT_ANNUITY` | — | 24,903 | — | 258,025 | — | 12 missing |',
    '| `CNT_CHILDREN` | 0 | 0 | — | **19** | — | 42 applicants report more than 5 children |',
    '| `CNT_FAM_MEMBERS` | — | — | — | **20** | — | 2 missing |',
    '| age (from `DAYS_BIRTH`) | 20.5 | — | 44.0 | 69.1 | — | plausible and bounded |',

    '> The `AMT_INCOME_TOTAL` maximum of 117 million against a median of 147,150 is the outlier that '
    'justifies the project\'s choice of `RobustScaler` over `StandardScaler`. Because `RobustScaler` '
    'centres on the median and scales by the interquartile range, that single value becomes a scaled '
    'magnitude of roughly 1,298 — visible in the notebook\'s own post-scaling summary — instead of '
    'distorting the mean and variance of the whole column. **This was a good decision and the report '
    'credits it as such**, though the project never states the reasoning.',

    '[FIGW reports/figures_new/F03_ext_source_by_target.png | 6.4 | The three external-bureau scores, '
    'plotted separately for repaid and defaulted applications. These are the strongest single predictors '
    'in the dataset, and the separation is visible by eye. `EXT_SOURCE_1` is missing for 56% of '
    'applicants — the histogram is drawn on the 44% that have it. **New analysis for this report.**]',

    '### 11.5 Correlation structure',

    'Correlations with the target are uniformly weak — the strongest is −0.179 — which is normal for '
    'credit data and is exactly why a tree ensemble that captures interactions outperforms a linear model '
    'here.',

    '| Rank | Variable | Correlation with `TARGET` |',
    '| --- | --- | --- |',
    '| 1 | `EXT_SOURCE_3` | **−0.1789** |',
    '| 2 | `EXT_SOURCE_2` | −0.1605 |',
    '| 3 | `EXT_SOURCE_1` | −0.1553 |',
    '| 4 | `DAYS_BIRTH` | **+0.0782** (younger applicants are riskier) |',
    '| 5 | `REGION_RATING_CLIENT_W_CITY` | +0.0609 |',
    '| 6 | `REGION_RATING_CLIENT` | +0.0589 |',
    '| 7 | `DAYS_LAST_PHONE_CHANGE` | +0.0552 |',
    '| 8 | `DAYS_ID_PUBLISH` | +0.0515 |',
    '| 9 | `REG_CITY_NOT_WORK_CITY` | +0.0510 |',
    '| 10 | `FLAG_EMP_PHONE` | +0.0460 |',
    '| — | `DAYS_EMPLOYED` | −0.0449 |',
    '| — | `AMT_GOODS_PRICE` | −0.0396 |',

    '**Multicollinearity is severe and the project missed it.** The audit found **112 pairs of numeric '
    'columns with |r| > 0.8**, including:',

    '| Pair | \\|r\\| | Why |',
    '| --- | --- | --- |',
    '| `DAYS_EMPLOYED` ~ `FLAG_EMP_PHONE` | **0.9998** | the sentinel 365243 occurs exactly when the '
    'applicant has no employer phone |',
    '| `YEARS_BUILD_AVG` ~ `YEARS_BUILD_MEDI` | 0.9985 | same quantity, two statistics |',
    '| `OBS_30_CNT_SOCIAL_CIRCLE` ~ `OBS_60_CNT_SOCIAL_CIRCLE` | 0.9985 | nested definitions |',
    '| `FLOORSMIN_AVG` ~ `FLOORSMIN_MEDI` | 0.9972 | same quantity |',
    '| eight further `*_AVG` ~ `*_MEDI` building pairs | > 0.99 | same quantity |',

    '! **The EDA notebook concluded "✅ Aucune multicolinéarité forte détectée (|r| > 0.8)"** — no strong '
    'multicollinearity detected. That conclusion is wrong, and the reason is a subtle bug: the cell '
    'computes the correlation matrix on `numerical_cols[:20]` — the **first twenty columns in file order**, '
    'which happen to be demographic and financial fields — and then reports the absence of collinearity '
    '*in that slice* as a property of the whole dataset. The 47 building columns, where all the '
    'collinearity lives, start at position 30. The notebook then prints its finding without qualification, '
    'and the printed summary of the EDA repeats it as an insight.',

    'The practical consequence is limited because gradient-boosted trees tolerate collinearity — but it '
    'is not zero: correlated features split their importance between one another, which is part of why '
    'the two importance rankings in §30.2 disagree so sharply, and it would have mattered a great '
    'deal to the logistic-regression baseline.',

    '[PB]',

    '## 12. Data quality register',

    'Each issue below was verified during this audit, and each carries the project\'s response and the '
    'audit\'s assessment of that response.',

    '### 12.1 The `DAYS_EMPLOYED` sentinel',

    '| Property | Value |',
    '| --- | --- |',
    '| Sentinel value | 365243 (= 1,000.7 years of employment) |',
    '| Rows affected | **55,374 (18.007%)** |',
    '| Legitimate range | −17,912 to −2 days |',
    '| Default rate among sentinel rows | **5.400%** |',
    '| Default rate among all other rows | **8.660%** |',

    'The sentinel encodes "not currently employed" — overwhelmingly pensioners. It is not noise; it '
    'carries a strong and *protective* signal, since pensioners default at roughly two-thirds the rate '
    'of the working population.',

    '**Project response.** `02_Preprocessing.ipynb` cell 12 creates a binary flag `DAYS_EMPLOYED_ANOMALY` '
    'and replaces the sentinel with the median of the non-sentinel values (−1,648 days). **This is the '
    'textbook-correct treatment** and the report credits it.',

    '**Audit finding.** The flag was then rendered useless by the encoding step. `DAYS_EMPLOYED_ANOMALY` '
    'has a LightGBM split importance of **0** — the model never split on it once — and a mean absolute '
    'SHAP value of **0.00000**, placing it 151st of 153 features. The reason is redundancy, and the audit '
    'quantified all of it: the flag correlates at **−0.9999** with `FLAG_EMP_PHONE`; **all 55,374 rows '
    'where `ORGANIZATION_TYPE = "XNA"` are exactly the 55,374 sentinel rows**; and 55,352 of those rows '
    'are also `NAME_INCOME_TYPE = Pensioner`. **The same fact is encoded four times over and the model '
    'simply picked one of the copies.** This is harmless for accuracy and actively misleading for '
    'interpretation — a reader of the importance table would conclude that unemployment status carries '
    'no signal, when in fact it carries a great deal and is being read off a different column.',

    '### 12.2 The `XNA` placeholder',

    '| Column | `XNA` count | Handling | Assessment |',
    '| --- | --- | --- | --- |',
    '| `CODE_GENDER` | **4** | → `"Unknown"`, then one-hot into `CODE_GENDER_Unknown` | correct, but '
    'creates a dummy column that fires on 4 of 307,511 rows |',
    '| `ORGANIZATION_TYPE` | **55,374** | → `"Unknown"`, then label-encoded | correct; note this is exactly '
    'the pensioner population |',

    'The four `XNA` gender rows have a default rate of 0.0% — all four repaid. A single dummy column '
    'trained on four observations is pure noise and, since the split is stratified on the target rather '
    'than on this column, those four rows may all land in one partition. **This is negligible for '
    'performance and is worth noting only as a hygiene point.**',

    '### 12.3 Identifier and leakage-risk audit',

    'The audit checked every column that could leak the outcome or act as an identifier.',

    '| Column | Risk | Finding |',
    '| --- | --- | --- |',
    '| `SK_ID_CURR` | identifier leakage | **correctly dropped** before modelling (notebook 02 cell 28). '
    'Retained in a variable `sk_id_curr` that is then never used |',
    '| `TARGET` | target leakage | correctly dropped from `X` |',
    '| `AMT_REQ_CREDIT_BUREAU_*` | temporal leakage | These count bureau enquiries in the hour, day, week, '
    'month, quarter and year **before the application**. They are legitimately pre-application, so no '
    'leakage — but they are the only columns whose timing needed checking, and the project never checks it |',
    '| `DAYS_LAST_PHONE_CHANGE` | temporal leakage | measured relative to application date; pre-application |',
    '| `FLAG_DOCUMENT_2..21` | post-decision leakage | 20 flags for documents supplied *with* the '
    'application; pre-decision |',
    '| `EXT_SOURCE_1/2/3` | **unknown provenance** | Kaggle documents these only as "Normalized score from '
    'external data source". **Whether they were computed before or after the loan outcome is not '
    'verifiable from available repository evidence.** They are also the three most predictive features. '
    'In a regulated model this would require vendor documentation before approval |',

    '> The last row is the most important open risk in the whole dataset and neither the project nor this '
    'audit can close it. If any `EXT_SOURCE` score were refreshed after origination, the model\'s '
    'performance would be optimistic. The audit\'s judgement — labelled as judgement — is that this is '
    'unlikely, because these features behave like bureau scores and the competition was widely replicated; '
    'but the file offers no proof either way.',

    '### 12.4 Temporal design — the missing dimension',

    'There is **no date column anywhere** in `application_train.csv`. Every time-like variable is a '
    'negative day-offset from the application date, and the application dates themselves are not '
    'disclosed. Three consequences follow, none of which the project addresses:',

    '- **A time-based split is impossible.** The 70/15/15 split is random, so training and test sets are '
    'drawn from the same time window. A real credit model must be validated *out of time*, because '
    'macroeconomic conditions and portfolio mix drift. The reported 0.7711 is therefore an '
    '**in-time** estimate and is optimistic relative to what the model would achieve on next year\'s '
    'applications, by an unknown margin.',
    '- **`HOUR_APPR_PROCESS_START` and `WEEKDAY_APPR_PROCESS_START` are the only surviving temporal '
    'signal**, and both are used as features. The hour of application ranks 24th in LightGBM importance, '
    'which is an operational artefact — branch opening hours, channel mix — rather than a credit-risk '
    'driver.',
    '- **No vintage analysis, no cohort tracking and no drift monitoring is possible** from this data.',

    '### 12.5 Remaining quality observations',

    '| Observation | Verified value | Comment |',
    '| --- | --- | --- |',
    '| `CNT_CHILDREN` up to 19 and `CNT_FAM_MEMBERS` up to 20 | 42 rows with > 5 children | plausible but '
    'extreme; untouched by the pipeline |',
    '| `FLAG_MOBIL` is 1 for 307,510 rows and 0 for exactly one | 2 distinct values | a near-zero-variance '
    'feature that survives into the model and can never split usefully |',
    '| `FLAG_DOCUMENT_3` fires on 71.0% of applicants; **9 of the 20 flags fire on fewer than 0.1%** | next '
    'highest are flags 6 (8.8%) and 8 (8.1%) | `DOCUMENTS_PROVIDED_RATIO` averages all 20, so it is '
    'effectively `FLAG_DOCUMENT_3 / 20` plus noise |',
    '| Building columns exist in `_AVG` / `_MODE` / `_MEDI` triplets | 47 columns, ~16 concepts | threefold '
    'redundancy retained throughout |',
    '| No `application_test.csv` predictions were ever produced | file present, never read | the '
    'competition deliverable was never attempted |',
]
