# -*- coding: utf-8 -*-
"""Report content, part F: Parts XII–XVI (reproducibility, audit, modernisation, limits, roadmap, defence)."""

BLOCKS = [
    '# Part XII — Reproducibility',

    '## 39. How to reproduce this project',

    'Every command below was executed during this audit on Windows 11 with Python 3.13.0. Commands that '
    'were **not** run are marked, with the reason.',

    '### 39.1 Environment',

    '[CODE]git clone <no remote exists — copy the folder>\n'
    'cd CreditRisk_ML_Project_Full\n'
    '\n'
    '# Windows\n'
    'INSTALLER.bat\n'
    '# or manually:\n'
    'python -m venv .venv\n'
    '.venv\\Scripts\\activate\n'
    'python -m pip install --upgrade pip\n'
    'pip install -r requirements_share.txt\n'
    '\n'
    '# macOS / Linux\n'
    'bash install.sh[/CODE]',

    '! **Use `requirements_share.txt`, not `requirements.txt`,** despite what `README.md`, `QUICKSTART.md`, '
    '`COMMANDS.md` and `GUIDE_INSTALLATION.md` all say. The pinned file specifies `numpy==1.26.2` and '
    '`scikit-learn==1.3.2`, which predate the Python 3.13 kernel the notebooks record. The `>=` file is '
    'what both installers actually use and what will resolve.',

    '### 39.2 Data',

    '[CODE]# The data ships with the repository at:\n'
    'data/raw/home-credit-default-risk/*.csv          # 2.4 GB, 10 files\n'
    '\n'
    '# If absent, download from:\n'
    '#   https://www.kaggle.com/c/home-credit-default-risk/data\n'
    '# and extract into that exact path. Only application_train.csv is required.[/CODE]',

    '**Path warning.** `COMMANDS.md` gives every data command as `data/raw/application_train.csv`. The '
    'file is actually at `data/raw/home-credit-default-risk/application_train.csv`. Every command in that '
    'document that touches data will fail as written.',

    '### 39.3 Running the pipeline',

    '[CODE]jupyter notebook\n'
    '# then execute, in order and top to bottom:\n'
    '#   notebooks/01_EDA.ipynb                     ~5 min   (documented)\n'
    '#   notebooks/02_Preprocessing.ipynb           ~10 min  writes 0.77 GB\n'
    '#   notebooks/03_Modeling.ipynb                ~15 min  writes 88 MB of models\n'
    '#   notebooks/04_SHAP_Interpretability.ipynb   ~5 min[/CODE]',

    '**Not executed by this audit, and why.** Running notebooks 02 and 03 would overwrite '
    '`data/processed/`, `models/` and `reports/` — destroying the very artefacts under examination. The '
    'brief requires the original repository to be preserved, so the audit reproduced the pipeline '
    '*out of tree* instead (§39.5), which is stronger evidence anyway: an independent reimplementation '
    'that agrees is more informative than a re-run of the same cells.',

    '**Known issues when running the notebooks as shipped:**',

    '- Notebook 01 cell 2 has a stored kernel-crash marker; the cell itself is only imports and paths.',
    '- Notebook 02 will consume roughly 4–6 GB of RAM at the SMOTE step and crashed on the original '
    'machine after the save.',
    '- Notebook 03 cell 19 (`RandomizedSearchCV`) **will fail** with `LightGBMError: Do not support '
    'special JSON characters in feature name`. Cell 20 depends on it and cannot run. To fix, insert '
    '`X_train_sample.columns = X_train_sample.columns.str.replace(r"[^A-Za-z0-9_]", "_", regex=True)` '
    'before the `fit`.',
    '- Notebook 03 also crashed after saving the models on the original machine.',
    '- All emoji `print` statements require a UTF-8 console; on Windows set `PYTHONIOENCODING=utf-8` or '
    'run `chcp 65001` first.',

    '### 39.4 Reproducing this report',

    'All fourteen audit scripts are read-only with respect to the original project and write only into '
    '`reports/{evidence,tables,figures_new,diagrams,logs,report_sources}/`.',

    '[CODE]set PYTHONIOENCODING=utf-8            # or export, on POSIX\n'
    '\n'
    'python reports/report_sources/audit_01_dataset.py                        # ~2 min\n'
    'python reports/report_sources/audit_02_models.py                         # ~30 s\n'
    'python reports/report_sources/audit_03_reevaluate.py                     # ~3 min\n'
    'python reports/report_sources/audit_04_threshold_calibration.py          # ~1 min\n'
    'python reports/report_sources/audit_05_fairness.py                       # ~20 s\n'
    'python reports/report_sources/audit_06_module_smoketest.py               # ~3 min\n'
    'python reports/report_sources/audit_07_leakage_calibration_experiments.py# ~8 min\n'
    'python reports/report_sources/audit_08_data_dictionary.py                # ~1 min\n'
    'python reports/report_sources/audit_09_figures.py                        # ~2 min\n'
    'python reports/report_sources/audit_10_diagrams.py                       # ~20 s\n'
    'python reports/report_sources/audit_11_inventory.py                      # ~3 min\n'
    'python reports/report_sources/audit_12_contradictions.py                 # ~1 min\n'
    'python reports/report_sources/audit_13_shap_recheck.py                   # ~40 s\n'
    'python reports/report_sources/audit_14_replacement_figures.py            # ~1 min\n'
    'python reports/report_sources/build_report.py                            # ~1 min[/CODE]',

    '### 39.5 Expected outputs, and the reproduction result',

    '| Artefact | Expected value | Verified |',
    '| --- | --- | --- |',
    '| `application_train.csv` shape | 307,511 × 122 | ✔ |',
    '| Processed feature matrix | 153 columns | ✔ |',
    '| Partition sizes | 215,257 / 46,127 / 46,127 | ✔ |',
    '| `best_model.joblib` | `LGBMClassifier`, MD5 `5719fef90a8d…` | ✔ |',
    '| Test ROC-AUC | **0.7711093656025646** | ✔ reproduced exactly |',
    '| Test recall / precision | 0.6777658 / 0.1796953 | ✔ |',
    '| SHAP top feature | `EXT_SOURCE_MEAN`, mean \\|φ\\| = 0.4245941 | ✔ reproduced to 10⁻¹⁷ |',
    '| Independent pipeline reimplementation | test AUC 0.77111 | ✔ five decimal places |',

    '### 39.6 Compatibility changes made during this audit',

    'The brief requires every compatibility modification to be documented. **No file belonging to the '
    'original project was modified.** Three adaptations were required inside the audit\'s own scripts, '
    'and none affects model behaviour:',

    '| # | Problem | Where | Change | Behavioural effect |',
    '| --- | --- | --- | --- | --- |',
    '| 1 | `HomeCredit_columns_description.csv` is Latin-1, not UTF-8; `pd.read_csv` raised '
    '`UnicodeDecodeError` at byte 0x85 | `audit_01`, `audit_08` | added `encoding=\'latin-1\'` fallback | '
    'none — read-only metadata |',
    '| 2 | `src` modules print emoji; on a cp1252 stdout every call raises `UnicodeEncodeError` | all '
    'audit scripts | run with `PYTHONIOENCODING=utf-8` | none — output encoding only. The failing log is '
    'preserved at `reports/logs/audit_06_smoketest_cp1252_FAILURE.log` |',
    '| 3 | scikit-learn ≥ 1.6 removed `CalibratedClassifierCV(cv=\'prefit\')` | `audit_07` (experiment '
    'E3) | used `FrozenEstimator(model)` instead, the documented replacement | none — identical semantics |',

    'One further version note, affecting the *project* rather than the audit: XGBoost 2.1.3 emits a '
    'serialisation warning when loading `xgboost.joblib`, because the model was pickled by an earlier '
    'release. The model loads and predicts correctly — verified — but `Booster.save_model()` in JSON or '
    'UBJ format would be the forward-compatible choice.',

    '[PB]',

    '# Part XIII — Technical Audit',

    '## 40. Findings register',

    'Findings are rated on likelihood of causing an incorrect conclusion or a production failure, and on '
    'the effort to remedy. Each carries the evidence that established it.',

    '### Critical',

    '**C-01 — The model output is presented as a probability and is not one.**',
    '[KV Evidence :: Mean predicted probability 0.3920 against an observed base rate of 0.0807 (4.86×); '
    'Brier 0.1838 against 0.0672 for an equivalent calibrated model; SHAP expected value 0.3709. '
    'Experiment E3, `reports/tables/experiment_calibration.csv`.]',
    '[KV Consequence :: Any consumption of the score as a default probability is wrong by roughly a factor '
    'of five. The threshold 0.50 "works" only because the miscalibration and the threshold happen to '
    'offset each other. All downstream economics, provisioning or pricing built on this score would be '
    'invalid.]',
    '[KV Remedy :: Wrap the model in `CalibratedClassifierCV(FrozenEstimator(m), method=\'sigmoid\')` '
    'fitted on the existing validation partition, and re-derive the threshold on the calibrated scale. '
    'Verified cost: 0.00000 AUC. Effort: one hour.]',

    '**C-02 — There is no reusable inference path.**',
    '[KV Evidence :: Only `scaler.joblib`, `label_encoders.joblib` and `feature_names.json` are persisted '
    '— the last two steps of a thirteen-step pipeline. The imputation medians, the dropped-column list '
    'and the twelve feature definitions exist only inside notebook cells. Chapter 33.]',
    '[KV Consequence :: The model cannot score a new applicant without a human re-implementing nine '
    'preprocessing steps, and cannot reproduce the imputation medians at all without re-reading the '
    'training data.]',
    '[KV Remedy :: A scikit-learn `Pipeline` / `ColumnTransformer` fitted inside the split, persisted as '
    'one object. This simultaneously fixes finding M-01. Effort: 1–2 days.]',

    '### High',

    '**H-01 — Two of the eleven EDA figures were rendered from synthetic random data.**',
    '[KV Evidence :: `08_correlation_analysis.png` displays four variables under a "Top 20 Variables" '
    'title and duplicates every bar; `09_days_employed_anomaly.png` shows a uniform distribution of ~1,000 '
    'points with identical left and right panels. Cell outputs report `DAYS_EMPLOYED` max −2 and "no '
    'EXT_SOURCE variable found", both impossible on the real data. Chapter 9.]',
    '[KV Consequence :: Two published figures describe data that does not exist, and one printed EDA '
    'conclusion ("no strong multicollinearity") is false — the real slice contains four pairs above 0.8 '
    'and the full frame contains 112.]',
    '[KV Remedy :: Delete the two figures; re-run the affected cells against the real data. Replacements '
    'are provided as figures F18 and F19. Remove the synthetic fallback from cell 4, or make it raise '
    'loudly. Effort: one hour.]',

    '**H-02 — `cross_validation_results.csv` is not a cross-validation table.**',
    '[KV Evidence :: The LightGBM row is a single validation score with `AUC_Std = 0.0`; the other three '
    'rows are 5-fold CV on a 30,000-row slice with reconfigured models. XGBoost appears at 0.7029 AUC and '
    '0.087 recall, against 0.7696 and 0.657 on the test set. §23.3.]',
    '[KV Consequence :: A reader taking the file at face value concludes the second-strongest model is the '
    'weakest. The artefact is more misleading than no artefact.]',
    '[KV Remedy :: Either run a real CV on all six shipped configurations, or delete the file. Effort: '
    'one hour of compute.]',

    '**H-03 — `learning_curves.png` diagnoses a model that was never shipped.**',
    '[KV Evidence :: The curve uses `LGBMClassifier(n_estimators=200)` with `max_depth` unset (LightGBM '
    'default: unlimited) on 30,000 rows, giving a train-validation gap of 0.2788 and a printed "significant '
    'overfitting risk" warning. The shipped model has `max_depth=6, num_leaves=31` on 215,257 rows and a '
    'gap of 0.053. §23.4.]',
    '[KV Consequence :: The most alarming figure in the repository describes a model that does not exist.]',
    '[KV Remedy :: Regenerate with the shipped configuration on the full training set. Effort: 15 minutes.]',

    '**H-04 — The shipped model\'s feature names do not match its input data.**',
    '[KV Evidence :: 19 of the model\'s 153 stored `feature_name_` entries differ from the columns of '
    '`X_test_scaled.csv` (`NAME_INCOME_TYPE_Commercial_associate` versus `…Commercial associate`). '
    'Verified in `audit_03`. Predictions are correct because LightGBM matches by position.]',
    '[KV Consequence :: A silent positional contract. Any future reordering of input columns produces '
    'wrong predictions with no error raised — the most dangerous class of failure.]',
    '[KV Remedy :: Sanitise column names once, before the split, so the same names flow to fitting, '
    'scoring and persistence. Add a regression test asserting `list(model.feature_name_) == '
    'list(X.columns)`. Effort: 30 minutes.]',

    '**H-05 — The 1,809-line `src/` package is dead code, and defective.**',
    '[KV Evidence :: Every exported class appears exactly once in the notebooks — on the import line. The '
    'one genuine call is to `DataLoader.load_application_train()`, which does not exist and fails '
    'silently inside a bare `except`. The documented end-to-end recipe raises `ValueError: could not '
    'convert string to float: \'25-35\'`. Chapter 7, smoke test 44 pass / 2 fail.]',
    '[KV Consequence :: A reader assessing this project by its module structure assesses code that '
    'produced none of the results and that fails when run. Three files carry three different sets of '
    'hyper-parameters.]',
    '[KV Remedy :: Either refactor the notebooks to use the package (and fix the two defects), or move '
    '`src/` to `experimental/` with a README stating it is unexercised. Effort: 1 day to fix, 5 minutes '
    'to label.]',

    '**H-06 — Hyper-parameter optimisation never ran, and the documentation claims it as a strength.**',
    '[KV Evidence :: `ValueError: All the 60 fits failed` … `LightGBMError: Do not support special JSON '
    'characters in feature name`. Cell 20 has execution count `None`. `PROJECT_SUMMARY.md` lists '
    '"Optimisation d\'hyperparamètres" among demonstrated skills. Chapter 22.]',
    '[KV Consequence :: The shipped hyper-parameters are unvalidated defaults; no regularisation was ever '
    'explored despite a 0.053 generalisation gap.]',
    '[KV Remedy :: Apply the two-line column sanitisation that cell 15 already uses, and re-run. Effort: '
    '10 minutes plus compute.]',

    '### Medium',

    '**M-01 — Preprocessing statistics are fitted before the split (four separate points).**',
    '[KV Evidence :: Steps 2, 3, 4 and 7 of Chapter 15 run on all 307,511 rows. Experiment E1 measures '
    'the leaked quantity (max median shift 0.92%, no unseen categories); experiment E2 measures the '
    'effect (test AUC −0.00077).]',
    '[KV Consequence :: Methodologically incorrect and would be flagged in any review; **practically '
    'immaterial at this sample size**. Rated Medium rather than High for exactly that reason.]',
    '[KV Remedy :: Subsumed by the `Pipeline` fix of C-02.]',

    '**M-02 — 475 MB of SMOTE data was produced, loaded, and never used.**',
    '[KV Evidence :: `X_train_balanced.csv` (395,760 × 153) is read by notebook 03 cell 4 and appears in '
    'no `fit` call. Experiment E4 shows training on it would have cost 0.0146 AUC.]',
    '[KV Consequence :: 62% of `data/processed/` is dead weight. Documentation implies resampling was '
    'evaluated; it was not.]',
    '[KV Remedy :: Delete the artefact, or use it and report the comparison. Effort: minutes.]',

    '**M-03 — Feature importance is mislabelled.**',
    '[KV Evidence :: `model.feature_importances_` defaults to `importance_type=\'split\'`; the axis is '
    'labelled "Importance (Gain)". §30.2.]',
    '[KV Consequence :: The reported "most important feature" (`PAYMENT_RATE`) is the most *frequently '
    'split* feature. By SHAP the answer is `EXT_SOURCE_MEAN`, at nearly 3× the contribution. Gender rises '
    'from 25th to 5th under the correct measure — a materially different picture.]',
    '[KV Remedy :: Use `importance_type=\'gain\'` or, better, report SHAP. Effort: one line.]',

    '**M-04 — The decision threshold is an unexamined library default.**',
    '[KV Evidence :: 0.50 appears nowhere as a decision; it is what `model.predict()` does. The '
    'repository\'s own `BusinessMetrics` class encodes a 1:5 cost ratio and is never called. §28.4.]',
    '[KV Consequence :: €2.08 million of avoidable misclassification cost on one test sample under the '
    'project\'s own assumptions.]',
    '[KV Remedy :: Elicit the cost ratio; read the threshold off the cost curve (now provided). Effort: '
    'one day, mostly stakeholder time.]',

    '**M-05 — Model selection ignores its own significance test.**',
    '[KV Evidence :: The notebook prints "no significant difference between lightgbm and xgboost" and the '
    'winner is not revisited. Test-set bootstrap intervals confirm it. Chapter 27.]',
    '[KV Remedy :: Add a tie-break rule — recall at the operating point, generalisation gap, or artefact '
    'size. Under a cost-aware rule CatBoost wins. Effort: one hour.]',

    '**M-06 — No tests exist, and the documentation claims a test workflow.**',
    '[KV Evidence :: No `tests/`, no `def test_`, no pytest import. `COMMANDS.md` documents '
    '`pytest tests/` and `pytest --cov=src tests/`. Chapter 34.]',
    '[KV Consequence :: At least three defects in this register (H-04, H-05, and the `CREDIT_DURATION` '
    'divergence) would have been caught by a single test each.]',
    '[KV Remedy :: The seven-test suite specified in §34.4. Effort: 1–2 days.]',

    '**M-07 — Seven relational tables, 58.5 million rows, are shipped and never used.**',
    '[KV Evidence :: Chapter 10.4. `DataLoader.load_bureau_data()` exists and is never called.]',
    '[KV Consequence :: The largest available performance gain — literature suggests 0.02–0.03 AUC — is '
    'left untouched, while 2.2 GB is carried.]',
    '[KV Remedy :: Aggregate bureau and instalment histories to `SK_ID_CURR` and join. Effort: 1–2 weeks.]',

    '**M-08 — Notebook execution states are interleaved and internally contradictory.**',
    '[KV Evidence :: Non-monotone execution counters; cells with output and no counter; two LightGBM '
    'training times reported for one model; the synthetic-data contamination of H-01. Chapter 9.]',
    '[KV Consequence :: Notebook output cannot be trusted as a record. This audit had to recompute '
    'everything from artefacts.]',
    '[KV Remedy :: Restart-and-run-all before every save; add `nbstripout` or a papermill-driven '
    'execution. Effort: process change.]',

    '**M-09 — Two conflicting dependency files, and the documentation points at the wrong one.**',
    '[KV Evidence :: §4.4. `requirements.txt` pins versions incompatible with the Python 3.13 kernel the '
    'notebooks record; four documents recommend it; both installers use the other file.]',
    '[KV Remedy :: Keep one file; generate a lock from the environment that actually worked. Effort: 30 '
    'minutes.]',

    '**M-10 — No subgroup or fairness assessment, on data rich in protected attributes.**',
    '[KV Evidence :: Chapters 36–37. Rejection-rate ratios of 1.67× (gender), 3.92× (age) and 2.04× '
    '(education), each exceeding the corresponding realised-risk ratio.]',
    '[KV Remedy :: Adopt the subgroup table of §37 as a standing evaluation artefact. Effort: the code '
    'already exists in `audit_05`.]',

    '### Low',

    '| ID | Finding | Evidence | Remedy |',
    '| --- | --- | --- | --- |',
    '| L-01 | `best_model.joblib` duplicates `lightgbm.joblib` byte for byte | identical MD5 | keep one, '
    'or make it a pointer |',
    '| L-02 | 688 MB ZIP duplicates the extracted raw data | file listing | delete |',
    '| L-03 | 0.77 GB persisted as CSV rather than Parquet | file listing | Parquet is ~5–10× smaller and '
    'preserves dtypes |',
    '| L-04 | The preprocessing summary cell names `.parquet` files that do not exist | notebook 02 cell '
    '36 | update the text |',
    '| L-05 | `config.py` is imported by nothing yet contains authoritative-looking parameters | §7.3 | '
    'use it or delete it |',
    '| L-06 | `README.md` still says results will be available "after the pipeline runs" | §6.2 | update |',
    '| L-07 | Two orphaned SHAP figures with no producing cell | §8.1 | delete |',
    '| L-08 | Figure 10 was never written; the numbering has a hole | §8.2 | regenerate |',
    '| L-09 | `src/` prints emoji, breaking on non-UTF-8 stdout | §7.4 | library code should not print |',
    '| L-10 | `ModelSaver` writes `.pkl`; every real artefact is `.joblib` | `src/modeling.py` | align |',
    '| L-11 | `CREDIT_DURATION` differs from `CREDIT_DURATION_YEARS` by a factor of 12 | §16.1 | align or '
    'rename |',
    '| L-12 | `DataSplitter` defaults to 60/20/20; the pipeline uses 70/15/15 | `src/data_processing.py` | '
    'align |',
    '| L-13 | `examples.py` blocks on `input()` and cannot run unattended | §7.5 | `argparse` |',
    '| L-14 | `config.py` names threshold 0.3 "conservative" and 0.7 "aggressive" — inverted for lending | '
    '`config.py` | rename |',
    '| L-15 | `FLAG_MOBIL` is constant for 307,510 of 307,511 rows and is kept as a feature | §12.5 | drop '
    'zero-variance features |',
    '| L-16 | `CODE_GENDER_Unknown` is a dummy trained on 4 observations | §12.2 | fold into the majority |',
    '| L-17 | No `.git` despite a Git section in `COMMANDS.md` and a configured `.gitignore` | file listing '
    '| `git init` |',
    '| L-18 | `statistical_tests.csv` covers 15 of 105 numeric variables and includes a column that is '
    'later dropped | §14.1 | run on all, or state the truncation |',
    '| L-19 | `application_test.csv` is shipped and never scored; no submission was produced | §10.4 | '
    'score it, or drop it |',
    '| L-20 | Six documentation files, mutually inconsistent, none current | Chapter 41 | consolidate to '
    'one |',

    '## 41. Documentation versus reality',

    'Twenty-eight documented claims were checked against the repository. The full register is in '
    '`reports/tables/documentation_vs_reality.csv`; the summary is:',

    '| Verdict | Count |',
    '| --- | --- |',
    '| Confirmed (including "confirmed exactly" and "corroborated") | 5 |',
    '| Success criteria met | 4 |',
    '| **Contradicted or partially contradicted** | **7** |',
    '| Outdated | 2 |',
    '| Diverges from the pipeline | 2 |',
    '| Other (stale path, wrong path, inconsistent, never loaded, unused dependency, not met, moot) | 8 |',

    '[TBL reports/tables/documentation_vs_reality.csv | Every documented claim checked against the '
    'repository, with the verdict and the evidence. | 28 | documented_claim,stated_in,verdict]',

    '**The seven contradictions, stated plainly:**',

    '1. `README.md` names the fourth notebook `04_Results_Analysis.ipynb`; the file is '
    '`04_SHAP_Interpretability.ipynb`.',
    '2. `README.md` lists "Neural Networks (MLP)" among models tested; no MLP was ever instantiated.',
    '3. `README.md` lists "Ensembles (Stacking, Blending)"; no such code exists anywhere.',
    '4. `README.md` lists NearMiss, Tomek Links and ENN under-sampling as used; they are imported and '
    'never called.',
    '5. `QUICKSTART.md` describes an `04_Optimization.ipynb` for hyper-parameter tuning; it does not '
    'exist, and the tuning that was attempted failed.',
    '6. `PROJECT_SUMMARY.md` lists hyper-parameter optimisation as a demonstrated skill; all 60 fits '
    'failed.',
    '7. `COMMANDS.md` documents `pytest tests/`; no tests exist.',

    '> **The pattern is consistent and worth naming.** The documentation describes the project the author '
    '*planned*, not the project that exists. `README.md` and `PROJECT_SUMMARY.md` were written before the '
    'work and never revised; `GUIDE_INSTALLATION.md` and `FICHIERS_A_PARTAGER.md` were written after and '
    'are accurate. **A reader should treat the last two as authoritative and the first four as an early '
    'design document.**',

    '## 42. Code-quality assessment',

    '| Dimension | Rating | Evidence |',
    '| --- | --- | --- |',
    '| Project structure | **good** | textbook `data/ notebooks/ src/ models/ reports/` layout with '
    'placeholders and a configured `.gitignore` |',
    '| Modularity (as written) | **good** | 28 classes, single-responsibility, factory pattern |',
    '| Modularity (as used) | **poor** | none of it executes; the notebooks are monolithic |',
    '| Docstring coverage | **excellent** | 100% of classes and functions in `src/`, Google style, typed '
    'argument descriptions |',
    '| Naming | **good** | descriptive and consistent; French comments with English identifiers, applied '
    'uniformly |',
    '| Inline commentary | **good** | notebooks carry markdown headers, a table of contents and section '
    'numbering |',
    '| Error handling | **poor** | bare `except:` hides a real defect; `try/except` around '
    '`cross_val_score` silently drops a model |',
    '| DRY | **poor** | imputation implemented twice in adjacent cells; the same pipeline implemented '
    'twice across `src/` and the notebooks; hyper-parameters declared in three places |',
    '| Reproducibility (seeding) | **good** | seed 42 everywhere, verified effective |',
    '| Reproducibility (environment) | **poor** | no lock, two conflicting requirement files |',
    '| Testing | **absent** | |',
    '| Version control | **absent** | |',
    '| Security | **not applicable** | no secrets, no network, no user input, no deserialisation of '
    'untrusted data |',
    '| Scalability | **poor** | everything in memory; two recorded kernel crashes; CSV round-trips |',
    '| Portability | **partial** | relative paths were deliberately used and work; emoji printing breaks '
    'on non-UTF-8 consoles |',

    '[PB]',

    '# Part XIV — The Original Project Against Current Practice',

    '## 43. What was reasonable, and what would be done differently',

    '> **A necessary correction before this chapter proceeds.** The brief framed this as an old project '
    'built when tooling was weaker. The evidence dates it to **January 2026** (§6.1). It is therefore '
    'judged against contemporary practice, not excused as legacy work. Where a choice was reasonable, '
    'that is said; where it lagged what was already standard at the time, that is said too.',

    '### 43.1 Choices that were sound',

    '| Choice | Assessment |',
    '| --- | --- |',
    '| Gradient boosting for tabular credit data | correct — still the state of the art for this data '
    'shape in 2026 |',
    '| ROC-AUC and average precision as primary metrics | correct for an 8% positive class |',
    '| Class weighting rather than resampling | correct, and experiment E4 confirms it beat SMOTE by '
    '0.0146 AUC |',
    '| `RobustScaler` given a 117-million income outlier | correct and deliberate-looking |',
    '| Comparing six algorithms rather than assuming one | correct |',
    '| A stratified three-way split with a genuinely held-out test set touched once | correct |',
    '| SHAP for interpretability | correct — the industry standard |',
    '| Bootstrap confidence intervals on AUC | above the level typically seen at this scale |',
    '| Domain-driven feature ratios | correct, and demonstrably productive (28.7% of importance) |',
    '| Relative paths for portability | correct and unusually considerate |',

    '### 43.2 Choices that were already behind practice in 2026',

    '| Area | What was done | What was already standard |',
    '| --- | --- | --- |',
    '| Pipeline construction | inline notebook cells | `Pipeline` / `ColumnTransformer` fitted inside the '
    'split — solves leakage and inference at once |',
    '| Experiment tracking | printed output | MLflow or Weights & Biases; both mature well before 2026 |',
    '| Hyper-parameter search | `RandomizedSearchCV`, failed | Optuna with pruning; strictly better and '
    'no harder |',
    '| Calibration | none | `CalibratedClassifierCV` has been in scikit-learn for a decade |',
    '| Categorical encoding | `LabelEncoder` on 58 unordered levels | CatBoost native handling, or target '
    'encoding with CV folds |',
    '| Missing values | median imputation | LightGBM, XGBoost and CatBoost all handle `NaN` natively and '
    'often better |',
    '| Data format | CSV | Parquet |',
    '| Version control | none | Git is not optional |',
    '| Testing | none | pytest plus a data-validation library |',
    '| Environment | two conflicting requirement files | `uv`, Poetry or a lock file |',
    '| Fairness | none | required by the EU AI Act for credit scoring, in force before this project was '
    'written |',
    '| Feature store / lineage | none | expected in any production credit pipeline |',

    '! **One item on that list is not merely good practice.** Consumer creditworthiness assessment is '
    'classified as high-risk under the EU AI Act, which entails obligations on data governance, technical '
    'documentation, record-keeping, transparency, human oversight and accuracy. An educational project '
    'incurs none of these obligations — but a reader should know that the *class of system* being built '
    'here is regulated, and that the project as constructed would satisfy almost none of the requirements.',

    '### 43.3 What a 2026 rebuild would look like',

    '**Kept unchanged:** the problem framing, the dataset, gradient boosting, ROC-AUC as the primary '
    'metric, class weighting, the engineered ratios, SHAP, the three-way split.',

    '**Changed:**',

    '1. A single `Pipeline` object encompassing all thirteen preprocessing steps, fitted inside the split, '
    'persisted as one artefact.',
    '2. Native `NaN` handling instead of median imputation, with missing-indicator features where '
    'missingness is informative (`OWN_CAR_AGE`, `EXT_SOURCE_1`).',
    '3. Aggregates from the bureau, instalment and previous-application tables — the single largest '
    'available gain.',
    '4. Optuna for hyper-parameter search, with the feature-name sanitisation applied once at the top.',
    '5. Probability calibration as a mandatory final stage.',
    '6. A cost curve and an explicitly chosen, documented threshold.',
    '7. Subgroup evaluation as a standing artefact of every run.',
    '8. A pytest suite covering schema, leakage, feature definitions and a model-regression fixture.',
    '9. MLflow for run tracking; Git for everything.',
    '10. A FastAPI scoring endpoint plus a batch scorer, both consuming the single pipeline artefact.',
    '11. Parquet throughout; the raw ZIP deleted.',
    '12. Optionally, an LLM layer translating SHAP contributions into plain-language adverse-action '
    'notices — a genuinely useful application of current tooling, and the one place where 2026 offers '
    'something that did not exist earlier.',

    '[PB]',

    '# Part XV — Limitations Register',

    '## 44. Complete limitation register',

    '| ID | Limitation | Evidence | Impact | Severity | Recommendation |',
    '| --- | --- | --- | --- | --- | --- |',
    '| L-A | Output is not a calibrated probability | mean 0.392 vs base rate 0.081; Brier 0.184 | any '
    'probabilistic use is wrong by ~4.9× | **Critical** | Platt or isotonic recalibration |',
    '| L-B | No reusable inference pipeline | only 3 of 13 steps persisted | model cannot be used | '
    '**Critical** | build and persist a `Pipeline` |',
    '| L-C | Single-table model; 7 tables and 58.5M rows unused | Chapter 10.4 | ~0.02–0.03 AUC left on '
    'the table | High | aggregate and join |',
    '| L-D | No out-of-time validation possible | no date column exists | stability over time unknown; '
    '0.7711 is an in-time estimate | High | acquire dates, or state the limitation |',
    '| L-E | Target definition incomplete (X and Y undisclosed) | Kaggle documentation | the model targets '
    'an unstated definition | High | document before any real use |',
    '| L-F | Threshold unexamined | 0.50 is a library default | €2.08M avoidable cost per test sample | '
    'High | derive from a cost curve |',
    '| L-G | No fairness assessment | Chapters 36–37 | 1.67×–3.92× rejection disparities unmeasured by '
    'the project | High | standing subgroup evaluation |',
    '| L-H | Hyper-parameters unvalidated | search failed | unknown headroom, likely small | Medium | fix '
    'and re-run |',
    '| L-I | Pre-split leakage at four points | Chapter 18 | measured effect −0.00077 AUC | Medium | '
    'Pipeline |',
    '| L-J | No tests, no version control | Chapter 34 | at least 3 defects went undetected | Medium | '
    'pytest + Git |',
    '| L-K | Two EDA figures are of synthetic data | Chapter 9 | two published figures are unusable | '
    'Medium | regenerate |',
    '| L-L | Reported CV and learning curves describe other models | §23.3–23.4 | actively misleading | '
    'Medium | regenerate or delete |',
    '| L-M | `src/` is unexercised and partly broken | Chapter 7 | misrepresents the engineering quality | '
    'Medium | fix or relabel |',
    '| L-N | Label-encoded high-cardinality categoricals | §15 step 7 | uninterpretable importances; '
    'harmed the linear baseline | Medium | target or native encoding |',
    '| L-O | No feature selection despite evidence that 25 features suffice | project\'s own SHAP output | '
    'unnecessary complexity and inference cost | Low | prune |',
    '| L-P | 1.4 GB of redundant storage (ZIP + unused SMOTE) | file listing | repository size | Low | '
    'delete |',
    '| L-Q | No monitoring or drift detection | Chapter 38 | cannot detect degradation | Low (given no '
    'deployment) | required before deployment |',
    '| L-R | Documentation contradicts the implementation in 7 places | Chapter 41 | readers are misled | '
    'Medium | consolidate to one accurate document |',
    '| L-S | Memory-bound; two recorded kernel crashes | notebook error outputs | cannot scale beyond one '
    'machine | Low | chunking or Parquet |',
    '| L-T | `EXT_SOURCE` provenance unknown | Kaggle documentation | possible undetected leakage in the '
    'three strongest features | Medium, unresolvable | document with the vendor |',

    '[PB]',

    '# Part XVI — Modernisation Roadmap',

    '## 45. Phased plan',

    'Nine phases, ordered by value per unit of effort. Phases 1 and 2 together are roughly one week and '
    'convert the project from an artefact into something usable.',

    '### Phase 1 — Trust and reproducibility (3–5 days)',
    '[KV Objective :: Make the project honest about itself and safe to re-run.]',
    '[KV Tasks :: `git init` and commit; delete the two synthetic figures and regenerate them; regenerate '
    'or delete `cross_validation_results.csv` and `learning_curves.png`; consolidate six documents into '
    'one accurate README; adopt one dependency file and generate a lock; restart-and-run-all every '
    'notebook and save clean.]',
    '[KV Deliverables :: A Git repository whose stored outputs are all from one execution; one accurate '
    'document; a lock file.]',
    '[KV Dependencies :: none.]',
    '[KV Acceptance :: every notebook runs top to bottom without error; no figure is derived from '
    'synthetic data; every documented claim is true.]',

    '### Phase 2 — Usability (3–5 days)',
    '[KV Objective :: Make the model callable and its output meaningful. Closes C-01 and C-02.]',
    '[KV Tasks :: Refactor the thirteen preprocessing steps into one `Pipeline`; fit inside the split; '
    'persist as one artefact; add `CalibratedClassifierCV`; produce the cost curve and choose a threshold '
    'with a stakeholder; write `predict.py` taking a CSV and returning scores.]',
    '[KV Deliverables :: `pipeline.joblib`; `predict.py`; a documented threshold with its cost '
    'justification.]',
    '[KV Dependencies :: Phase 1.]',
    '[KV Acceptance :: a raw applicant CSV scores end to end in one call; the Brier score is below 0.08; '
    'the threshold has a written rationale.]',

    '### Phase 3 — Data quality and coverage (2–3 weeks)',
    '[KV Objective :: Capture the largest remaining performance gain.]',
    '[KV Tasks :: Aggregate `bureau`, `bureau_balance`, `previous_application`, `installments_payments`, '
    '`POS_CASH_balance` and `credit_card_balance` to `SK_ID_CURR`; add missing-indicator features; switch '
    'to native `NaN` handling; move to Parquet; delete the duplicate ZIP.]',
    '[KV Deliverables :: an extended feature matrix; a documented aggregation specification.]',
    '[KV Dependencies :: Phase 2 (so features flow through the pipeline).]',
    '[KV Acceptance :: test AUC improves by at least 0.01 with no new leakage; repository size falls '
    'below 2 GB.]',

    '### Phase 4 — Modelling rigour (1 week)',
    '[KV Objective :: Validate the model choice properly.]',
    '[KV Tasks :: Fix and run the hyper-parameter search under Optuna; run genuine stratified CV on all '
    'six shipped configurations; regenerate learning curves with the shipped configuration; run a paired '
    'DeLong test; explore regularisation; prune to the ~25 features that carry 80% of SHAP importance and '
    'measure the cost.]',
    '[KV Deliverables :: a defensible model-selection record; a validated hyper-parameter set.]',
    '[KV Dependencies :: Phase 3.]',
    '[KV Acceptance :: every reported CV number describes the model it claims to describe.]',

    '### Phase 5 — Explainability and fairness (1 week)',
    '[KV Objective :: Meet the standard a credit model is held to.]',
    '[KV Tasks :: Make the subgroup table of §37 a standing output; test mitigations and measure their '
    'AUC cost; implement adverse-action reason codes from SHAP; add SHAP stability analysis across '
    'resamples; export the logistic-regression coefficients as a challenger explanation.]',
    '[KV Deliverables :: a fairness report per model version; a reason-code generator.]',
    '[KV Dependencies :: Phase 2.]',
    '[KV Acceptance :: no model version ships without a subgroup table; any applicant can be given three '
    'intelligible reasons.]',

    '### Phase 6 — Testing and CI (1 week)',
    '[KV Objective :: Prevent silent breakage.]',
    '[KV Tasks :: Implement the seven tests of §34.4; add data validation; wire GitHub Actions to run '
    'tests on push; add a model-regression fixture.]',
    '[KV Deliverables :: a passing test suite; a CI badge.]',
    '[KV Dependencies :: Phase 1.]',
    '[KV Acceptance :: `pytest` passes; a deliberate feature-order change fails the suite.]',

    '### Phase 7 — Serving (1–2 weeks)',
    '[KV Objective :: Expose the model.]',
    '[KV Tasks :: FastAPI endpoint with Pydantic request validation; a batch scorer; a Dockerfile; '
    'structured logging of every prediction; a Streamlit review interface if a human-in-the-loop step '
    'is wanted.]',
    '[KV Deliverables :: a containerised service with an OpenAPI schema.]',
    '[KV Dependencies :: Phases 2 and 6.]',
    '[KV Acceptance :: a POST with an invalid payload returns a 422 rather than a wrong score.]',

    '### Phase 8 — MLOps (2–3 weeks)',
    '[KV Objective :: Make the lifecycle manageable.]',
    '[KV Tasks :: MLflow tracking and registry; DVC for data versioning; automated retraining; a model '
    'card per version.]',
    '[KV Dependencies :: Phases 6 and 7.]',
    '[KV Acceptance :: any historical model version can be reproduced from its recorded run.]',

    '### Phase 9 — Monitoring (ongoing)',
    '[KV Objective :: Detect degradation before it costs money.]',
    '[KV Tasks :: PSI on feature and score distributions; monthly AUC and calibration on matured '
    'outcomes; subgroup metrics over time; alerting thresholds.]',
    '[KV Dependencies :: Phases 7 and 8, plus a date field the current data does not have.]',
    '[KV Acceptance :: score-distribution drift is detected within one reporting period.]',

    '[PB]',

    '### 45.1 If only one week were available',

    '1. **Day 1** — `git init`; delete the two synthetic figures; regenerate the misleading CV and '
    'learning-curve artefacts; fix `README.md`.',
    '2. **Days 2–3** — build and persist the `Pipeline`.',
    '3. **Day 4** — calibrate; produce the cost curve; choose and document a threshold.',
    '4. **Day 5** — write `predict.py`, the schema test and the model-regression test.',

    '> That week closes both Critical findings, three of the six High findings, and turns a set of files '
    'into something that can be handed to another engineer.',

    '[PB]',

    '# Part XVII — Understanding and Defending This Project',

    '## 46. The ten-minute explanation',

    '> **If you had to explain this entire project to a supervisor in ten minutes, this is what you need '
    'to understand.**',

    '**The problem.** Home Credit lends to customers with little or no traditional credit history. For '
    'each application they want to know how likely the customer is to fall behind on the early '
    'instalments. Getting it wrong is asymmetric: declining a good customer costs one loan\'s margin, '
    'while accepting one who defaults costs a large part of the principal.',

    '**The data.** 307,511 real loan applications, each described by 122 attributes — income, loan size, '
    'instalment, age, employment, family, housing, twenty document flags and three anonymised external '
    'credit-bureau scores. 8.07% of them experienced payment difficulty. The dataset is severely '
    'incomplete: about one cell in four is empty, and 67 of the 122 columns have gaps.',

    '**The target.** A binary flag: 1 if the client was late by more than an undisclosed number of days '
    'on one of the first instalments, 0 otherwise. Be precise about this — it is *early-life payment '
    'difficulty*, not lifetime default, and the exact thresholds are not published.',

    '**The preparation.** Thirteen steps. Drop the 17 columns that are more than 60% empty; fill the rest '
    'with medians; fix a sentinel value of 365243 in `DAYS_EMPLOYED` that appears in 18% of rows and '
    'really means "not employed"; encode the categorical columns by cardinality; and build twelve derived '
    'features — mostly ratios like instalment-to-income, and averages of the three bureau scores. That '
    'leaves 153 features. Split 70/15/15, stratified, seed 42. Scale using `RobustScaler` fitted on the '
    'training partition only.',

    '**The models.** Six: logistic regression as a baseline, a decision tree, a random forest, and three '
    'gradient-boosting libraries — XGBoost, LightGBM and CatBoost. All six handle the 11.4:1 class '
    'imbalance through class weighting rather than resampling. Selection was on validation ROC-AUC.',

    '**The result.** LightGBM won with a test ROC-AUC of **0.7711** — a Gini of 0.54 and a KS of 0.41, '
    'which is normal territory for an application-only consumer scorecard. At the 0.50 threshold it '
    'catches 68% of defaults, and 18% of the applicants it flags actually default. It declines 30% of '
    'applications, and the bad rate among those it approves falls from 8.1% to 3.7%.',

    '**What drives it.** The three external bureau scores and their average dominate — `EXT_SOURCE_MEAN` '
    'alone is nearly three times more influential than the next feature. After that come the engineered '
    'ratios `PAYMENT_RATE` and `CREDIT_DURATION`, the loan amounts, age, and employment tenure. The '
    'twelve engineered features are 8% of the feature count and carry 29% of the model\'s explanatory '
    'work — that is the single best result in the project.',

    '**The three things you must say before anyone else does.** First, **the score is not a calibrated '
    'probability** — the model averages 0.39 against a true default rate of 0.08 because of the class '
    'weighting, so it ranks well and its numbers are not probabilities. Second, **the threshold of 0.50 '
    'was never chosen** — it is the scikit-learn default, and under the project\'s own cost assumptions '
    '0.65 would be better. Third, **seven of the eight data tables were never used** — the model sees '
    'only the application form, not the applicant\'s repayment history.',

    '## 47. Questions you should expect, and honest answers',

    '#### Why this problem?',
    'Consumer credit risk is a well-defined supervised problem with an asymmetric, quantifiable cost of '
    'error and a public benchmark dataset. It also exercises the whole toolkit: severe class imbalance, '
    'heavy missingness, mixed data types, interpretability requirements and a genuine deployment story.',

    '#### Why this dataset?',
    'Home Credit is the largest public credit dataset with a relational structure and an official data '
    'dictionary — 307,511 labelled applications and 58 million rows of behavioural history. **Be honest '
    'that only the application table was used**, and that this is the project\'s biggest limitation, not '
    'a design choice.',

    '#### Why this target, and what exactly does it mean?',
    '`TARGET = 1` means the client had a late payment beyond X days on one of the first Y instalments. '
    '**X and Y are not disclosed by the data provider.** So the model predicts early-life delinquency '
    'against an undisclosed definition. Saying this proactively is far better than being caught by it.',

    '#### Why these features?',
    'All 122 raw columns minus 17 dropped for emptiness, plus twelve derived. The derived ones follow '
    'credit intuition: affordability ratios (instalment to income, loan to income), a tenor proxy '
    '(instalment to principal), employment stability normalised by age, and aggregates of the three '
    'bureau scores. Their measured contribution — 28.7% of total split importance from 7.8% of the '
    'features — justifies them.',

    '#### Why LightGBM?',
    'It had the highest validation AUC and was the fastest to train. **But state the caveat**: its margin '
    'over XGBoost is 0.0015 AUC with a bootstrap interval of ±0.0075, so the three boosters are '
    'statistically indistinguishable. On a cost-weighted view CatBoost would arguably be the better '
    'choice, because it delivers 2.6 points more recall at the same threshold with a third of the '
    'overfitting.',

    '#### Why ROC-AUC rather than accuracy?',
    'Accuracy is meaningless at 8% prevalence — predicting "nobody defaults" scores 91.9%, and this model '
    'scores 72.4%, which sounds worse and is far better. ROC-AUC measures ranking quality independent of '
    'threshold and prevalence. Average precision is reported alongside it because it is more sensitive to '
    'performance on the rare class. **The one metric that should also have been reported is Brier score, '
    'and it was not — that omission is why the calibration problem went unnoticed.**',

    '#### What is data leakage, and did this project have any?',
    'Leakage is any flow of information from the evaluation data into the training process. **Yes, at '
    'four points**: the drop list, the imputation medians, the sentinel-replacement median and the '
    'categorical encoders are all fitted on all 307,511 rows before the split. The scaler and SMOTE are '
    'correctly fitted on training data only. **The magnitude was measured, not guessed**: rebuilding the '
    'pipeline leakage-free moves test AUC by −0.00077, about a twentieth of the metric\'s own confidence '
    'interval. It is a process defect, not a results defect — and knowing the difference is the point.',

    '#### How did you prevent overfitting?',
    'Depth limits (`max_depth=6`, `num_leaves=31`), row and column subsampling at 0.8, a low learning '
    'rate of 0.05, and a held-out test set touched exactly once. The evidence it worked is the '
    'train-validation gap: 0.053 for LightGBM against 0.175 for the random forest, which is the model '
    'that genuinely did overfit. **Be careful with the learning-curve figure in the repository** — it '
    'reports a gap of 0.279, but it measures an unbounded-depth LightGBM on a 30,000-row slice, not the '
    'shipped model.',

    '#### Why is precision only 18%?',
    'Because defaults are 8% of the population. Of every 100 applicants flagged, about 18 truly default — '
    'a 2.2× lift over the base rate. This is the arithmetic of rare events, not a failure. The right '
    'response is to note that the model concentrates risk well: the riskiest decile defaults at 28% '
    'against 0.74% in the safest, a 38-fold separation.',

    '#### What would happen if you deployed this tomorrow?',
    'It could not be deployed, and that is the honest answer. There is no saved preprocessing pipeline — '
    'only the scaler and the encoders, the last two of thirteen steps — so scoring a new applicant '
    'requires re-implementing nine steps by hand, and the imputation medians were never saved at all. '
    'Add to that the uncalibrated output, the unexamined threshold and the absence of input validation. '
    'Roughly two days of work would close the two critical gaps.',

    '#### What are the ethical concerns?',
    'The data contains gender, age, marital status, education, housing, occupation, region and even how '
    'many people in the applicant\'s social circle defaulted. The model uses them — gender is the fifth '
    'most influential input by SHAP. Measured on the test set, it declines 41.5% of men against 24.8% of '
    'women, and 50.2% of applicants under 30 against 12.8% of those over 60. Those ratios (1.67× and '
    '3.92×) **exceed the underlying risk ratios** (1.47× and 2.25×), so the model amplifies existing '
    'differences. That is not proof of unlawful discrimination — the disparities track real differences '
    'in the sample — but it does mean that any real use would require the disparities to be measured, '
    'justified and monitored. **The project measures none of them.**',

    '#### What would you improve first?',
    'In order: calibrate the probabilities (one hour, no AUC cost); build and persist a real pipeline '
    '(two days, makes the model usable); choose the threshold from a cost curve (one day, worth €2.08 '
    'million per test sample under the project\'s own assumptions); and then join the seven unused '
    'tables, which is where the remaining 0.02–0.03 AUC lives.',

    '#### Is 0.7711 good?',
    'For an application-only model on this dataset, yes — published work with the same single table '
    'clusters in the 0.75–0.78 range, so this sits at the strong end, and the feature engineering '
    'deserves the credit. Full-feature models using the relational tables reach 0.79–0.80. **Say both '
    'halves of that sentence.**',

    '#### How do you know the numbers are real?',
    'Because they were reproduced independently. Every model artefact was reloaded and rescored, and '
    'every recorded metric matched to floating-point precision. The entire pipeline was reimplemented '
    'from specification and reproduced the headline test AUC of 0.77111 to five decimal places, five '
    'library versions later. The SHAP analysis reproduced to 10⁻¹⁷ and satisfies the additivity identity '
    'to 10⁻¹⁵.',

    '[PB]',

    '## 48. The three sentences to remember',

    '1. **What it is:** a LightGBM classifier that ranks consumer-loan applicants by the risk of early '
    'payment difficulty, reaching a test ROC-AUC of 0.7711 — a Gini of 0.54 — on 46,127 held-out '
    'applications, using only the application form.',
    '2. **What is genuinely good about it:** the results are exactly reproducible, the metric choices are '
    'right for an imbalanced problem, and twelve lines of feature engineering produced 29% of the '
    'model\'s explanatory power.',
    '3. **What is genuinely missing from it:** the score is not a calibrated probability, the decision '
    'threshold was never chosen, there is no way to score a new applicant, and seven of the eight '
    'available data tables were never opened.',
]
