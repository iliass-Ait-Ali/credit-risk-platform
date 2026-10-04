# -*- coding: utf-8 -*-
"""Report content, part D: Part V (modelling) and Part VI (evaluation)."""

BLOCKS = [
    '# Part V — Machine Learning and Statistical Modelling',

    '## 19. Problem formulation',

    '### 19.1 The mathematics of what is being estimated',

    'Let each application be described by a feature vector **x** ∈ ℝ¹⁵³ (after the thirteen preprocessing '
    'steps of Chapter 15) and let *y* ∈ {0, 1} be the payment-difficulty label. The project seeks a '
    'function',

    '[EQ f : ℝ¹⁵³ → [0, 1],    f(x) ≈ P(Y = 1 | X = x)]',

    'and derives a hard decision by thresholding it:',

    '[EQ ŷ = 1 if f(x) ≥ τ,  else 0,   with τ = 0.50 throughout the project]',

    'From the repository\'s own evidence, the two classes mean:',

    '| Value | Meaning (from `HomeCredit_columns_description.csv`) | Count | Share |',
    '| --- | --- | --- | --- |',
    '| `y = 1` | "client with payment difficulties: late payment more than X days on at least one of the '
    'first Y instalments" | 24,825 | 8.07% |',
    '| `y = 0` | "all other cases" | 282,686 | 91.93% |',

    '### 19.2 What each model optimises',

    'The six models do not optimise the same objective, and the differences explain much of the results '
    'table.',

    '| Model | Loss minimised | Weighting applied |',
    '| --- | --- | --- |',
    '| Logistic Regression | weighted log-loss + L2 penalty (C = 1.0) | `class_weight=\'balanced\'` → w₁ = 6.19 |',
    '| Decision Tree | weighted Gini impurity, greedily | `class_weight=\'balanced\'` |',
    '| Random Forest | weighted Gini per tree, then averaged | `class_weight=\'balanced\'` |',
    '| XGBoost | log-loss, second-order gradient boosting, L2-regularised leaves | '
    '`scale_pos_weight = 11.387` |',
    '| LightGBM | log-loss, leaf-wise gradient boosting | `class_weight=\'balanced\'` → w₁ = 6.19 |',
    '| CatBoost | log-loss, ordered boosting with oblivious trees | `auto_class_weights=\'Balanced\'` |',

    'For the boosters the objective is the weighted binary cross-entropy',

    '[EQ L = − Σᵢ wᵧᵢ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ]]',

    'with w₁ ≫ w₀. **The weighting is the reason the output is not a calibrated probability**: minimising '
    'a re-weighted loss produces a model calibrated to the re-weighted population, in which the positive '
    'class appears roughly six times more common than it really is. Chapter 26 measures exactly that.',

    '### 19.3 What is actually selected on',

    'Model selection uses ROC-AUC on the validation partition:',

    '[EQ AUC = P( f(x⁺) > f(x⁻) )  for a random default x⁺ and a random non-default x⁻]',

    'This is a **ranking** criterion. It is invariant under any strictly increasing transformation of *f*, '
    'so it is completely blind to the calibration problem. Selecting on AUC while deploying a threshold at '
    '0.50 is the central methodological tension in the project, and it is never articulated in the '
    'repository.',

    '[PB]',

    '## 20. The models, one by one',

    'This chapter treats each of the six models at the depth the audit brief requires: how the algorithm '
    'works, why it plausibly belongs in this comparison, exactly how it was configured, what it achieved, '
    'and what its specific strengths and weaknesses are **in this problem**. Configurations are read from '
    'the saved artefacts, not from the notebook text, so they are the parameters that genuinely produced '
    'the results.',

    '> **Reading note.** "Documented reasoning" means the repository states why. "Audit interpretation" '
    'means the reasoning is the auditor\'s reconstruction. The two are never merged.',

    '### 20.1 Logistic Regression — the baseline',

    '#### Theory',

    'Logistic regression models the log-odds of the positive class as a linear function of the features:',

    '[EQ ln( p / (1 − p) ) = β₀ + β₁x₁ + … + β₁₅₃x₁₅₃]',

    'so that p = σ(β·x) with σ the logistic function. Coefficients are fitted by maximising the '
    '(weighted) likelihood, here with an L2 penalty of strength C = 1.0 and the L-BFGS quasi-Newton '
    'solver, capped at 1,000 iterations. Each coefficient has a direct reading: exp(βⱼ) is the '
    'multiplicative effect on the odds of default per one-unit increase in feature j, holding everything '
    'else fixed.',

    '#### Why it belongs here',

    '**Documented reasoning:** the notebook labels it *"Modèle simple et interprétable comme baseline"*. '
    '**Audit interpretation:** it is also the *incumbent* in credit risk. Regulated scorecards are '
    'logistic regressions, so this model is not merely a sanity check — it is the benchmark any '
    'replacement must beat by enough to justify its opacity.',

    '#### Configuration, as saved',

    '[CODE]LogisticRegression(C=1.0, class_weight=\'balanced\', solver=\'lbfgs\',\n'
    '                   max_iter=1000, random_state=42)\n'
    'n_features_in_ = 153   ·   artefact 6 KB[/CODE]',

    '#### Results',

    '| | Train | Validation | Test (recomputed) |',
    '| --- | --- | --- | --- |',
    '| ROC-AUC | 0.7481 | 0.7481 | **0.7506** |',
    '| PR-AUC | — | 0.2292 | 0.2243 |',
    '| Recall @ 0.50 | 0.6867 | 0.6802 | 0.6888 |',
    '| Precision @ 0.50 | 0.1591 | 0.1580 | 0.1608 |',
    '| Fit time | 35.98 s | | |',

    '#### Assessment',

    '- **The train-validation gap is 0.00001.** This is the most striking single number in the comparison '
    'table: the model has essentially no variance error. It is underfitting, not overfitting, and every '
    'point of AUC it lacks is bias.',
    '- **It is the slowest model to fit** — 36 seconds against LightGBM\'s 5 — because L-BFGS on 153 '
    'correlated, robust-scaled features converges slowly. That is a nice irony worth noting: the simplest '
    'model is the most expensive to train here.',
    '- **The 0.021 AUC gap to LightGBM is the entire case for using a booster.** In Gini terms that is '
    '0.501 versus 0.542. Whether 4 Gini points justifies replacing a fully interpretable, regulator-'
    'friendly model with a 300-tree ensemble is a business judgement, not a technical one — and the '
    'project never poses the question.',
    '- **Its coefficients were never examined.** The artefact contains `coef_`, which would have given '
    'signed, magnitude-ordered, directly interpretable effects for all 153 features. The project runs SHAP '
    'on LightGBM instead and never looks at the one model whose interpretation is free.',
    '- **Limitation in this problem:** linearity in the log-odds cannot represent the interactions the '
    'boosters exploit — for example that a high `PAYMENT_RATE` matters more for young applicants. It is '
    'also the one model genuinely harmed by the label-encoding of `ORGANIZATION_TYPE` (Chapter 15), since '
    'it must read those arbitrary integer codes as an ordered scale.',

    '### 20.2 Decision Tree — the interpretable non-linear model',

    '#### Theory',

    'A CART tree recursively partitions the feature space, at each node choosing the split that maximally '
    'reduces impurity. With Gini impurity for a node containing class proportions pₖ:',

    '[EQ Gini = 1 − Σₖ pₖ²]',

    'Growth is constrained by `max_depth`, `min_samples_split` and `min_samples_leaf`. Predicted '
    'probability at a leaf is the (weighted) class frequency in that leaf.',

    '#### Why it belongs here',

    '**Audit interpretation** (the notebook gives no reason): a single tree is the natural bridge between '
    'the linear baseline and the ensembles. It captures interactions, produces human-readable rules, and '
    'establishes how much of the boosters\' advantage comes from non-linearity as opposed to ensembling.',

    '#### Configuration, as saved',

    '[CODE]DecisionTreeClassifier(criterion=\'gini\', max_depth=10, min_samples_split=20,\n'
    '                       min_samples_leaf=10, class_weight=\'balanced\', random_state=42)\n'
    'artefact 100 KB[/CODE]',

    '#### Results',

    '| | Train | Validation | Test (recomputed) |',
    '| --- | --- | --- | --- |',
    '| ROC-AUC | 0.7834 | 0.7022 | **0.7108** |',
    '| PR-AUC | — | 0.1899 | 0.1975 |',
    '| Recall @ 0.50 | 0.7396 | 0.6412 | 0.6552 |',
    '| Precision @ 0.50 | 0.1702 | 0.1477 | 0.1511 |',

    '#### Assessment',

    '- **Worst of the six on every metric**, and the only model that scores below the linear baseline. '
    'Its train-validation gap of 0.081 shows it is already overfitting at depth 10, while still being '
    'less accurate than a linear model — the classic single-tree failure mode of high variance and high '
    'bias at once.',
    '- **Its one real advantage was never used.** A depth-10 tree yields readable rules '
    '(`sklearn.tree.export_text`) that a credit committee can inspect directly. The project neither '
    'exported nor visualised the tree.',
    '- **Its role in the comparison is nonetheless valuable**: it shows that non-linearity alone loses to '
    'linearity here, and therefore that the boosters\' 0.06 AUC advantage over it comes from ensembling '
    'and regularisation, not from the ability to model interactions per se.',

    '### 20.3 Random Forest — bagged trees',

    '#### Theory',

    'A random forest fits B trees, each on a bootstrap resample of the training rows, and at each split '
    'considers only a random subset of features (√p by default, so ≈ 12 of 153 here). Predictions are '
    'averaged:',

    '[EQ p̂(x) = (1/B) Σᵦ p̂ᵦ(x)]',

    'Two sources of randomness — row bootstrapping and feature subsampling — decorrelate the trees, which '
    'is what makes averaging reduce variance. If individual trees have variance σ² and pairwise '
    'correlation ρ, the ensemble variance is ρσ² + (1−ρ)σ²/B: the second term vanishes with more trees, '
    'the first does not, which is why decorrelation matters more than tree count.',

    '#### Why it belongs here',

    '**Audit interpretation:** the standard strong non-linear baseline, robust to hyper-parameters, and '
    'the natural contrast with boosting — bagging reduces variance, boosting reduces bias.',

    '#### Configuration, as saved',

    '[CODE]RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=10,\n'
    '                       min_samples_leaf=5, class_weight=\'balanced\',\n'
    '                       n_jobs=-1, random_state=42)\n'
    'artefact 88.0 MB  —  1,000× larger than the logistic-regression model[/CODE]',

    '#### Results',

    '| | Train | Validation | Test (recomputed) |',
    '| --- | --- | --- | --- |',
    '| ROC-AUC | **0.9174** | 0.7428 | **0.7494** |',
    '| PR-AUC | — | 0.2221 | 0.2230 |',
    '| Recall @ 0.50 | 0.7924 | **0.4573** | **0.4662** |',
    '| Precision @ 0.50 | 0.3312 | **0.2049** | **0.2100** |',
    '| Accuracy @ 0.50 | 0.8541 | **0.8129** | — |',

    '#### Assessment',

    '- **The train-validation gap of 0.175 is by far the largest in the comparison** and is the clearest '
    'overfitting signal in the project. Two hundred trees of depth 15, each able to isolate handfuls of '
    'training rows, memorise the training set — and only 0.743 of that transfers.',
    '- **Its behaviour at the 0.50 threshold is qualitatively different from every other model.** Recall '
    'collapses to 0.466 while precision rises to 0.210 and accuracy jumps to 0.813. This is not because '
    'the model ranks worse — its AUC is competitive with logistic regression — but because **averaging 200 '
    'trees pulls predicted probabilities towards the centre**, so far fewer applicants clear 0.50. It is a '
    'calibration artefact, and it is exactly the kind of thing that makes fixed-threshold comparisons '
    'misleading (§28.4).',
    '- **It scores the best F1 in the validation table (0.2830)** and would win a naive "best F1" '
    'selection. The project correctly selected on AUC instead.',
    '- **88 MB for 0.7494 AUC.** The same accuracy is available from a 1.1 MB LightGBM model that also '
    'scores 0.022 higher. In any deployed setting this artefact would be indefensible on size alone.',

    '### 20.4 XGBoost — regularised gradient boosting',

    '#### Theory',

    'Gradient boosting builds an additive model F(x) = Σₘ ηfₘ(x) in which each new tree fits the negative '
    'gradient of the loss at the current prediction. XGBoost\'s specific contribution is a second-order '
    'expansion with explicit regularisation of the tree structure:',

    '[EQ Obj = Σᵢ [ gᵢ fₘ(xᵢ) + ½ hᵢ fₘ(xᵢ)² ] + γT + ½λ Σⱼ wⱼ²]',

    'where gᵢ and hᵢ are the first and second derivatives of the loss, T is the number of leaves and wⱼ '
    'the leaf weights. Trees are grown level-wise (depth-first, all nodes at a depth split before '
    'descending). Row subsampling (`subsample`) and column subsampling (`colsample_bytree`) add '
    'stochasticity.',

    '#### Configuration, as saved',

    '[CODE]XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,\n'
    '              subsample=0.8, colsample_bytree=0.8,\n'
    '              scale_pos_weight=11.38746619094205,\n'
    '              eval_metric=\'auc\', random_state=42)\n'
    'artefact 1.33 MB[/CODE]',

    '#### Results',

    '| | Train | Validation | Test (recomputed) |',
    '| --- | --- | --- | --- |',
    '| ROC-AUC | 0.8474 | 0.7632 | **0.7696** |',
    '| PR-AUC | — | 0.2546 | 0.2515 |',
    '| Recall @ 0.50 | 0.7778 | 0.6412 | 0.6571 |',
    '| Precision @ 0.50 | 0.2143 | 0.1780 | 0.1840 |',
    '| Fit time | 12.35 s | | |',

    '#### Assessment',

    '- **Statistically indistinguishable from the winner.** Test AUC 0.7696 against LightGBM\'s 0.7711, '
    'with 95% bootstrap intervals [0.7613, 0.7769] and [0.7636, 0.7786] — heavily overlapping.',
    '- **Its train gap of 0.084 is larger than LightGBM\'s 0.053**, so it is the more overfit of the two '
    'boosters at these settings.',
    '- **It is the model with the anomalous imbalance handling** (§17.2): `scale_pos_weight = 11.387` is '
    '1.84× the effective weight the other five receive. Its lower recall at 0.50 relative to CatBoost is '
    'partly this artefact.',
    '- **It appears in the project\'s cross-validation table with a completely different configuration** '
    '(`n_estimators=200, scale_pos_weight=3`, no depth cap) and scores 0.7029 there — 0.06 below its own '
    'held-out result. Chapter 23 explains why that row must not be read as a cross-validated estimate of '
    'the shipped model.',
    '- **Loading its artefact emits a version warning** in XGBoost 2.1.3: models serialised with pickle by '
    'an earlier release are not the recommended format. `Booster.save_model` (JSON/UBJ) would be forward-'
    'compatible. The model loads and scores correctly regardless — verified.',

    '### 20.5 LightGBM — the selected model',

    '#### Theory',

    'LightGBM is gradient boosting with three specific engineering choices that matter here:',

    '- **Leaf-wise growth.** Where XGBoost splits every node at a depth before descending, LightGBM always '
    'splits the leaf with the highest loss reduction. This produces deeper, more asymmetric trees for the '
    'same leaf budget — more expressive, and more prone to overfitting unless `num_leaves` is controlled. '
    'Here `num_leaves = 31` with `max_depth = 6` (which caps 2⁶ = 64 leaves, so `num_leaves` binds).',
    '- **Histogram-based splitting.** Continuous features are bucketed into 255 bins once, so split '
    'finding is O(bins) rather than O(rows). This is why it fits in 5 seconds where XGBoost takes 12.',
    '- **GOSS and EFB.** Gradient-based one-side sampling keeps large-gradient rows and subsamples small-'
    'gradient ones; exclusive feature bundling merges mutually exclusive sparse features — directly '
    'relevant here, where 38 of the 153 features are one-hot dummies.',

    '#### Configuration, as saved',

    '[CODE]LGBMClassifier(n_estimators=300, max_depth=6, num_leaves=31,\n'
    '               learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,\n'
    '               min_child_samples=20, class_weight=\'balanced\',\n'
    '               random_state=42, verbose=-1)\n'
    'artefact 1.08 MB  —  byte-identical to best_model.joblib[/CODE]',

    '#### Results',

    '| | Train | Validation | Test (recomputed) |',
    '| --- | --- | --- | --- |',
    '| ROC-AUC | 0.8191 | **0.7663** | **0.7711** |',
    '| PR-AUC | — | **0.2549** | **0.2531** |',
    '| Recall @ 0.50 | 0.7454 | 0.6662 | 0.6778 |',
    '| Precision @ 0.50 | 0.1949 | 0.1750 | 0.1797 |',
    '| Balanced accuracy | — | — | 0.7031 |',
    '| Brier score | — | — | 0.1838 |',
    '| Fit time | 5.27 s | | |',

    '#### Assessment',

    '- **Best on every ranking metric on both validation and test**, and the fastest to fit. On the merits '
    'available to the project, it is a defensible choice.',
    '- **The smallest train-validation gap of the three boosters** (0.053), so it also generalises best — '
    'a consequence of `num_leaves = 31` acting as a real constraint.',
    '- **Its margin over XGBoost is not statistically supported.** 0.0015 AUC against a bootstrap interval '
    'width of 0.015. Chapter 27 develops this.',
    '- **It carries a latent fragility.** LightGBM refuses feature names containing characters it treats '
    'as JSON-special, so the notebook sanitised the training columns with '
    '`str.replace(\'[^A-Za-z0-9_]\', \'_\')` before fitting — but then scored and saved against the '
    '*unsanitised* frame. The audit verified the consequence: **19 of the model\'s 153 stored feature '
    'names differ from the columns of `X_test_scaled.csv`** (for example `NAME_INCOME_TYPE_Commercial_'
    'associate` in the model versus `NAME_INCOME_TYPE_Commercial associate` in the data). Predictions are '
    'nevertheless correct, because LightGBM matches by **position**, not by name. That is precisely the '
    'danger: a silent positional match means any future reordering of the input columns would produce '
    'wrong predictions with no error raised. This is finding **H-04** in Chapter 40.',

    '### 20.6 CatBoost — ordered boosting',

    '#### Theory',

    'CatBoost differs from the other boosters in two ways relevant here. **Ordered boosting** computes '
    'each row\'s residual using a model trained only on rows preceding it in a random permutation, which '
    'removes the subtle target leakage that ordinary boosting introduces through repeated use of the same '
    'rows for both gradient estimation and fitting. **Oblivious trees** use the same split condition at '
    'every node of a given depth, producing perfectly balanced trees — a strong regulariser and extremely '
    'fast to evaluate.',

    '#### Configuration, as saved',

    '[CODE]CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05,\n'
    '                   auto_class_weights=\'Balanced\', random_state=42, verbose=0)\n'
    'artefact 356 KB  —  the smallest of the three boosters[/CODE]',

    '#### Results',

    '| | Train | Validation | Test (recomputed) |',
    '| --- | --- | --- | --- |',
    '| ROC-AUC | 0.7803 | 0.7622 | **0.7668** |',
    '| PR-AUC | — | 0.2497 | 0.2493 |',
    '| Recall @ 0.50 | 0.7116 | **0.6813** | **0.6952** |',
    '| Precision @ 0.50 | 0.1746 | 0.1674 | 0.1717 |',
    '| Fit time | 11.04 s | | |',

    '#### Assessment',

    '- **The best-generalising model in the comparison**, with a train-validation gap of only 0.018 — a '
    'third of LightGBM\'s and a fifth of XGBoost\'s. Ordered boosting and oblivious trees are doing '
    'exactly what they are designed to do.',
    '- **The highest recall of any model at the 0.50 threshold** (0.695 on test), which matters '
    'considerably in a setting where a missed default costs five times a wrongly declined application. '
    '**On a cost-weighted view CatBoost, not LightGBM, would be the better default choice** — a point '
    'developed in §28.4.',
    '- **Its principal advantage was thrown away.** CatBoost handles categorical features natively, using '
    'ordered target statistics that are far superior to the arbitrary label-encoding applied in '
    'preprocessing. Because the notebook feeds it the already-encoded matrix and passes no `cat_features` '
    'argument, **CatBoost sees `ORGANIZATION_TYPE` as a meaningless integer just like everyone else**. '
    'The one model that could have solved the encoding problem of Chapter 15 was prevented from doing so.',
    '- It also leaves an unrequested `catboost_info/` directory in `notebooks/` — the only training log in '
    'the project, and, through its `tmp` subdirectory\'s timestamp, the sole surviving evidence of when '
    'the project actually ran.',

    '### 20.7 Models present in the codebase but never trained',

    '| Model | Where it is defined | Status |',
    '| --- | --- | --- |',
    '| `MLPClassifier` (100, 50), ReLU, Adam, early stopping | `src/modeling.py` → `NeuralNetworkModels` | '
    '**never instantiated.** `README.md` lists "Neural Networks (MLP)" among models tested |',
    '| `GradientBoostingClassifier` | `src/modeling.py` → `EnsembleModels` | never instantiated |',
    '| `AdaBoostClassifier` | imported in notebook 03 cell 2 | never instantiated |',
    '| Stacking / Blending ensembles | `README.md` §Phase 5 | **no such code exists anywhere** |',
    '| "LightGBM Tuned" | notebook 03 cell 20 | the cell was never executed (Chapter 22) |',

    '[PB]',

    '## 21. The training pipeline',

    '[FIG reports/diagrams/D05_training_pipeline.png | The training, selection and evaluation flow of '
    '`03_Modeling.ipynb`, including the branch that failed and the cell that consequently never ran.]',

    '### 21.1 Exact sequence',

    '1. Read eight CSV files from `data/processed/` — including the 475 MB balanced set that is then '
    'never used.',
    '2. Define `evaluate_model()`, which fits, predicts on train and validation, and returns thirteen '
    'metrics plus wall-clock fit time.',
    '3. Fit the six models in order, appending each result to `all_results` and each fitted object to '
    '`trained_models`.',
    '4. Attempt `RandomizedSearchCV` on LightGBM — **fails, all 60 fits**.',
    '5. Cross-validate three models on a 30,000-row slice; append LightGBM\'s single validation score to '
    'the same table.',
    '6. Draw learning curves for a LightGBM variant on the same 30,000-row slice.',
    '7. Bootstrap 500 AUC replicates per model on the validation set and compare confidence intervals.',
    '8. Sort by `Val_AUC`, declare the winner, score it once on the test set, plot the confusion matrix.',
    '9. Persist seven `.joblib` files and four result tables.',

    '### 21.2 Reproducibility and seeding',

    '| Control | Present? | Detail |',
    '| --- | --- | --- |',
    '| Global seed | yes | `RANDOM_STATE = 42` and `np.random.seed(42)` in all four notebooks |',
    '| Split seed | yes | `random_state=42` on both `train_test_split` calls |',
    '| Model seeds | yes | all six estimators carry `random_state=42` |',
    '| Resampling seed | yes | `SMOTE(random_state=42)` |',
    '| Bootstrap seed | yes | `np.random.seed(RANDOM_STATE)` inside the CI function |',
    '| SHAP sample seed | yes | `np.random.seed(42)` before `np.random.choice` |',
    '| Environment lock | **no** | no `pip freeze`, no lock file, no container |',
    '| Data versioning | **no** | no checksum, no DVC, no manifest |',
    '| Execution order enforcement | **no** | notebooks; and they were in fact run out of order (Chapter 9) |',

    '> **Verdict: statistically reproducible, operationally not.** The audit\'s independent '
    'reimplementation reproduced the headline test AUC to five decimal places across five library-version '
    'gaps (§18.5), so the seeding genuinely works. But nothing prevents a future reader from installing '
    'different versions, running cells out of order, or overwriting `data/processed/` — and the notebooks '
    'themselves demonstrate that the last two of those actually happened.',

    '### 21.3 Cost and footprint',

    '| Stage | Time | Output |',
    '| --- | --- | --- |',
    '| Preprocessing (notebook 02) | ~10 min documented | 0.77 GB |',
    '| Six model fits | 5.3 + 6.9 + 24.6 + 12.3 + 11.0 + 36.0 ≈ **96 s** | in memory |',
    '| SMOTE | 2.8 s measured by this audit | 475 MB, unused |',
    '| Bootstrap CIs (6 models × 500) | not recorded | one CSV |',
    '| Model persistence | seconds | 88 MB |',
    '| SHAP (notebook 04) | 0.9 s for 500 rows | 7 figures |',

    'The entire modelling stage costs about a minute and a half of CPU. **Every performance constraint in '
    'this project is memory, not compute** — both recorded kernel crashes follow large writes, and the '
    '0.77 GB of CSV is read back in full by two later notebooks.',

    '[PB]',

    '## 22. Hyper-parameter optimisation — a documented failure',

    'This chapter exists because the failure is instructive, is fully recorded in the notebook, and was '
    'reproduced independently during this audit.',

    '### 22.1 What was attempted',

    '[CODE]param_distributions = {\n'
    '    \'n_estimators\':      [200, 300, 400, 500],\n'
    '    \'max_depth\':         [4, 6, 8, 10],\n'
    '    \'learning_rate\':     [0.01, 0.05, 0.1],\n'
    '    \'subsample\':         [0.7, 0.8, 0.9],\n'
    '    \'colsample_bytree\':  [0.7, 0.8, 0.9],\n'
    '    \'min_child_samples\': [20, 50, 100],\n'
    '    \'reg_alpha\':         [0, 0.1, 1],\n'
    '    \'reg_lambda\':        [0, 0.1, 1] }\n'
    '\n'
    'RandomizedSearchCV(lgb_base, param_distributions, n_iter=20,\n'
    '                   cv=StratifiedKFold(3, shuffle=True, random_state=42),\n'
    '                   scoring=\'roc_auc\', n_jobs=-1)\n'
    '   .fit(X_train.iloc[:50000], y_train.iloc[:50000])[/CODE]',

    'The search space is sensible: 4 × 4 × 3 × 3 × 3 × 3 × 3 × 3 = 11,664 combinations, sampled 20 times, '
    '3-fold CV, on a 50,000-row slice. As a design it is proportionate.',

    '### 22.2 What happened',

    '[CODE]ValueError: All the 60 fits failed.\n'
    '...\n'
    'lightgbm.basic.LightGBMError: Do not support special JSON characters in feature name.[/CODE]',

    '### 22.3 Root cause, verified',

    'LightGBM stores feature names in a JSON model dump and rejects names containing characters it '
    'treats as special — commas, spaces, slashes, brackets. Nineteen of the 153 feature names offend, all '
    'of them one-hot dummies generated by `pd.get_dummies` from categorical *values* that contain '
    'punctuation:',

    '| Offending feature name | Source category value |',
    '| --- | --- |',
    '| `NAME_TYPE_SUITE_Spouse, partner` | comma |',
    '| `WALLSMATERIAL_MODE_Stone, brick` | comma |',
    '| `NAME_HOUSING_TYPE_House / apartment` | slashes and spaces |',
    '| `NAME_EDUCATION_TYPE_Secondary / secondary special` | slashes and spaces |',
    '| `NAME_FAMILY_STATUS_Single / not married` | slashes and spaces |',
    '| `NAME_INCOME_TYPE_Commercial associate` | space |',
    '| … 13 more | spaces |',

    '**The author had already met and solved this problem.** Cell 15, thirty lines earlier, fits the '
    'production LightGBM model on a sanitised copy:',

    '[CODE]X_train_clean.columns = X_train_clean.columns.str.replace(\n'
    '    \'[^A-Za-z0-9_]\', \'_\', regex=True)[/CODE]',

    'The tuning cell simply does not apply the same fix. Two lines would have made it work — the audit '
    'confirmed this by hitting the identical error in its own experiment E2 and resolving it with exactly '
    'that substitution.',

    '### 22.4 Consequences',

    '1. **`random_search.best_params_` never exists.** Cell 20, which builds `lgb_tuned` from it, has '
    'execution count `None` — it was never run. **"LightGBM Tuned" appears in the notebook\'s narrative '
    'and in no artefact.**',
    '2. **The shipped model uses hand-picked hyper-parameters**: 300 estimators, depth 6, learning rate '
    '0.05, subsample 0.8, colsample 0.8 — reasonable defaults, and never validated against alternatives.',
    '3. **No regularisation was ever explored.** `reg_alpha` and `reg_lambda` appear only in the failed '
    'grid; the shipped model uses LightGBM\'s defaults (0 and 0). Given the 0.053 train-validation gap, '
    'some L1/L2 would plausibly have helped.',
    '4. **The selection cell contains dead fallback logic.** '
    '`best_model_key = \'lightgbm_tuned\' if \'lightgbm_tuned\' in trained_models else …` — a branch that '
    'can never be taken because the tuned model was never created.',
    '5. **`PROJECT_SUMMARY.md` lists "Optimisation d\'hyperparamètres" as a demonstrated skill.** It is '
    'the clearest documentation-versus-reality contradiction in the repository.',

    '> **How much was left on the table?** Not verifiable without running the search, and this audit '
    'deliberately did not run it — that would be *improving* the project rather than *documenting* it. '
    'What can be said from the evidence: published results on this dataset with application-table features '
    'only cluster in the 0.75–0.78 AUC range, and 0.7711 sits at the upper end of that band. **A working '
    'search would most likely have gained hundredths, not tenths.** The failure is a process defect of '
    'real significance and a performance defect of small significance.',

    '[PB]',

    '## 23. Model selection — the logic and its flaws',

    '### 23.1 How the winner was chosen',

    'Sort the six validation results by `Val_AUC` descending; take the first row; map its name back to a '
    'fitted object; score once on the test set; save. Executed exactly as described, with no manual '
    'intervention.',

    '**What is right about it:** AUC is the appropriate primary criterion for an imbalanced ranking '
    'problem, the test set is touched exactly once, and the selection is made on validation rather than '
    'on test.',

    '### 23.2 Flaw 1 — the margin is inside the noise',

    'The notebook itself computes bootstrap confidence intervals and prints the correct conclusion:',

    '[CODE]⚠️ Pas de différence significative entre lightgbm et xgboost\n'
    '   (Les intervalles de confiance se chevauchent)[/CODE]',

    '"No significant difference between LightGBM and XGBoost — the confidence intervals overlap." **This '
    'is printed and then ignored.** The winner had already been chosen in an earlier cell, and no cell '
    'revisits the decision. Chapter 27 extends the analysis to the test set and reaches the same verdict.',

    '### 23.3 Flaw 2 — the reported cross-validation is not a cross-validation',

    '`reports/results/cross_validation_results.csv` is the most misleading artefact in the repository. It '
    'presents four rows in one sorted table, as though they were comparable:',

    '[TBL reports/results/cross_validation_results.csv | The project\'s `cross_validation_results.csv` '
    'exactly as saved. Three rows are genuine 5-fold cross-validation on a 30,000-row slice; the top row '
    'is not a cross-validation at all. | 4 | Model,AUC_Mean,AUC_Std,Recall_Mean,Precision_Mean,F1_Mean]',

    'Four separate problems compound here:',

    '1. **The LightGBM row is a single validation-set score with `AUC_Std` hard-coded to 0.0.** The cell '
    'appends it manually because LightGBM had failed inside `cross_val_score` for the same feature-name '
    'reason as the tuning search. It is 0.7663 — the full-data validation score — sitting in a column of '
    '30,000-row CV means.',
    '2. **The three genuine rows use a 30,000-row slice**, one seventh of the training data, so their AUCs '
    'are systematically depressed.',
    '3. **The slice is `X_train.iloc[:30000]` — the first 30,000 rows, not a random sample.** The rows '
    'come from a shuffled split so this is not catastrophic, but it is not a designed subsample either.',
    '4. **The three models are reconfigured** and no longer match the shipped ones: Random Forest becomes '
    '`n_estimators=100, max_depth=10`; XGBoost becomes `n_estimators=200, scale_pos_weight=3` with no '
    'depth cap.',

    '! The table therefore reports **XGBoost at 0.7029 AUC and recall 0.087** — a model that scores 0.7696 '
    'and 0.657 on the test set. A reader taking this table at face value would conclude XGBoost is the '
    'weakest model in the project. It is the second strongest.',

    '### 23.4 Flaw 3 — the learning curve diagnoses a model that was never shipped',

    '`reports/figures/learning_curves.png` reports a train score of 0.9961, a validation score of 0.7174 '
    'and a gap of 0.2788, printing *"🔴 Risque d\'overfitting significatif"*. Read alone, that figure '
    'suggests the shipped model is catastrophically overfit.',

    'It is not measuring the shipped model. The curve uses `LGBMClassifier(n_estimators=200)` with '
    '**`max_depth` unset** — LightGBM\'s default is unlimited depth — on the same 30,000-row slice with '
    '3-fold CV. An unbounded LightGBM on 20,000 training rows will memorise them. The shipped model, '
    'with `max_depth=6` and `num_leaves=31` on 215,257 rows, has a train-validation gap of **0.053** — '
    'a fifth of what the figure reports.',

    '> Both `cross_validation_results.csv` and `learning_curves.png` are **valid outputs of the code that '
    'produced them and invalid descriptions of the shipped model**. They are the two artefacts in this '
    'repository most likely to mislead a reader who does not open the notebook, and they are recorded as '
    'findings H-02 and H-03.',

    '### 23.5 Flaw 4 — one criterion, several dimensions',

    'Selection considered AUC alone. Four other dimensions were available in the same table and were not '
    'weighed:',

    '| Dimension | Best model | LightGBM\'s position |',
    '| --- | --- | --- |',
    '| Test ROC-AUC | **LightGBM 0.7711** | 1st |',
    '| Test PR-AUC | **LightGBM 0.2531** | 1st |',
    '| Test recall @ 0.50 (the costly error) | **CatBoost 0.6952** | 3rd (0.6778) |',
    '| Generalisation gap | **CatBoost 0.018** | 2nd (0.053) |',
    '| Artefact size | Logistic Regression 6 KB | 3rd (1.08 MB) |',
    '| Fit time | **LightGBM 5.3 s** | 1st |',
    '| Interpretability | Logistic Regression / Decision Tree | last |',

    '**Audit view:** LightGBM is a reasonable choice and CatBoost is an equally reasonable one. Given that '
    'the cost of a missed default is stated in the project\'s own code as five times the cost of a wrongly '
    'declined application, and given that CatBoost delivers 2.6 percentage points more recall at the same '
    'threshold with a third of the overfitting, **a cost-aware selection would have chosen CatBoost**. '
    'That the project did not is a consequence of selecting on a threshold-free ranking metric and then '
    'deploying at a fixed threshold — the tension identified in §19.3.',

    '[PB]',

    '# Part VI — Model Evaluation',

    '## 24. Metrics, recomputed from the artefacts',

    'Every number in this part was produced by `audit_03_reevaluate.py`, which loads each `.joblib` file '
    'and scores it against `X_val_scaled.csv` and `X_test_scaled.csv`. Nothing is copied from the '
    'notebooks.',

    '### 24.1 Verification against the project\'s own records',

    '[TBL reports/tables/recorded_vs_recomputed_validation.csv | Validation AUC and recall as recorded by '
    'the project against values recomputed by this audit. Every delta is exactly zero. | 6 | model,'
    'recorded_val_auc,recomputed_val_auc,delta,recorded_val_recall,recomputed_val_recall]',

    '[TBL reports/tables/recorded_vs_recomputed_test.csv | The six test metrics in `test_metrics.csv` '
    'against this audit\'s independent recomputation. The largest discrepancy is 5.6 × 10⁻¹⁷ — floating-'
    'point representation error, not a difference. | 6 | metric,recorded,recomputed,delta]',

    '> **The published results are exact.** This is worth stating without qualification, because the rest '
    'of this report catalogues a long list of process defects, and it would be easy to leave the '
    'impression that the numbers themselves are unreliable. They are not. `test_metrics.csv`, '
    '`model_comparison_results.csv`, `auc_confidence_intervals.csv`, `feature_importance.csv` and '
    '`shap_feature_importance.csv` all reproduce to floating-point precision.',

    '### 24.2 The full metric table',

    '[TBL reports/tables/recomputed_metrics_all_models.csv | Complete recomputed metrics for all six '
    'models on the test partition (46,127 applications, 3,724 defaults, threshold 0.50), ordered by AUC. | '
    '6 | model,test_roc_auc,test_pr_auc,test_recall,test_precision,test_f1,test_specificity,'
    'test_balanced_accuracy,test_log_loss,test_brier]',

    '### 24.3 What each metric means here, and what it is worth',

    '**ROC-AUC = 0.7711.** The probability that a randomly chosen defaulter is scored above a randomly '
    'chosen non-defaulter. A coin flip scores 0.5, perfection 1.0. It is threshold-free and prevalence-'
    'invariant, which is why it is the right primary metric for an 8% positive class — and also why it '
    'says nothing about whether the probabilities are meaningful. In credit-industry terms the equivalent '
    'Gini coefficient is 2 × 0.7711 − 1 = **0.542**. An application-only consumer scorecard in the 0.50–'
    '0.60 Gini range is normal and usable; bureau-augmented models reach 0.60–0.70.',

    '**PR-AUC (average precision) = 0.2531.** The area under the precision-recall curve. The no-skill '
    'baseline is the prevalence, 0.0807, so the model achieves **3.1× the no-skill baseline**. This is '
    'the metric that tells the honest story about deployment: because positives are rare, even a good '
    'ranker produces mostly false alarms at any useful recall.',

    '**Accuracy = 0.7242.** Materially *worse* than the 91.93% obtained by predicting "nobody defaults". '
    'This is not a defect — it is the direct consequence of class weighting, which deliberately trades '
    'majority-class accuracy for minority-class recall. **Accuracy is the wrong metric here and the '
    'project was right to relegate it**, though it still prints it in every table.',

    '**Balanced accuracy = 0.7031.** The mean of sensitivity (0.678) and specificity (0.728). A far more '
    'honest single number than accuracy for this problem, and one the project never computes. Added by '
    'this audit.',

    '**Recall = 0.6778.** Of 3,724 real defaults, 2,524 are caught and 1,200 are missed.',

    '**Precision = 0.1797.** Of every 100 applicants the model flags, about 18 would actually have '
    'defaulted and 82 would have repaid. At an 8% base rate this is a 2.2× lift over blind rejection — '
    'unimpressive-looking, and normal.',

    '**F1 = 0.2841.** The harmonic mean of the two. Reported for completeness; it implicitly weights false '
    'positives and false negatives equally, which contradicts the project\'s own 1:5 cost assumption, so '
    'it should not drive any decision here.',

    '**Specificity = 0.7283.** 72.8% of good applicants are correctly approved — equivalently, **27.2% of '
    'good applicants are wrongly declined**. In a real portfolio this is the number the commercial side '
    'would object to first.',

    '**Log loss = 0.5451 and Brier = 0.1838.** Both are *proper scoring rules*, meaning they reward '
    'calibration as well as ranking, and both are poor — a well-calibrated model of identical '
    'discriminative power achieves 0.2427 and 0.0672 respectively (Chapter 26). **These two numbers are '
    'the quantitative statement of the calibration problem**, and neither appears anywhere in the project.',

    '[PB]',

    '## 25. Curves, thresholds and the business geometry of the model',

    '[FIG reports/figures_new/F05_roc_pr_all_models.png | ROC and precision-recall curves for all six '
    'models on the test set. The ROC panel shows the three boosters as almost indistinguishable; the PR '
    'panel, which is far more informative at 8% prevalence, separates them slightly more and shows how '
    'quickly precision decays as recall rises. **New analysis for this report.**]',

    '[FIG reports/figures_new/F06_model_ranking_ci.png | Test ROC-AUC with 1,000-replicate bootstrap '
    'confidence intervals. LightGBM, XGBoost and CatBoost overlap substantially; the two tree-free models '
    'and the single tree are clearly separated. **New analysis for this report.**]',

    '[FIG reports/figures_new/F07_overfitting_gap.png | Train versus validation AUC. Random Forest\'s '
    '0.175 gap and CatBoost\'s 0.018 gap are the two extremes; LightGBM sits comfortably in between. '
    '**New analysis for this report.**]',

    '[FIG reports/figures_new/F12_confusion_matrices.png | LightGBM confusion matrices at the shipped '
    'threshold of 0.50 and at the cost-optimal 0.65 derived in §28.4. Moving the threshold gives up '
    '859 caught defaults (2,524 → 1,665) to avoid 6,375 wrongly declined applicants (11,522 → 5,147). '
    '**New analysis for this report.**]',

    '### 25.1 The confusion matrix at the shipped operating point',

    '| | Predicted repay | Predicted default | Row total |',
    '| --- | --- | --- | --- |',
    '| **Actually repaid** | 30,881 (TN, 72.8%) | 11,522 (FP, 27.2%) | 42,403 |',
    '| **Actually defaulted** | 1,200 (FN, 32.2%) | 2,524 (TP, 67.8%) | 3,724 |',
    '| **Column total** | 32,081 | 14,046 | 46,127 |',

    'Read as a lending decision at threshold 0.50: the model **declines 14,046 of 46,127 applications '
    '(30.4%)** to avoid 2,524 defaults, and in doing so wrongly declines 11,522 customers who would have '
    'repaid. Among the 32,081 it approves, 1,200 default — a **bad rate of 3.74% in the approved book, '
    'down from 8.07% in the applicant pool**. That single sentence is the clearest statement of what this '
    'model is worth, and it appears nowhere in the project.',

    '### 25.2 The threshold sweep',

    '[TBL reports/tables/threshold_sweep_lightgbm_test.csv | **New analysis.** Nineteen operating points '
    'from 0.05 to 0.95, with approval rate, precision, recall, specificity and the bad rate inside the '
    'approved book. This is the table the project needed and never produced. | 19 | threshold,'
    'approval_rate,precision,recall,specificity,bad_rate_in_approved]',

    '[FIG reports/figures_new/F10_threshold_cost.png | **New analysis.** Left: how recall, precision, '
    'approval rate and approved-book bad rate move together as the threshold changes. Right: total '
    'misclassification cost under three assumptions, using the project\'s own default costs. The '
    'cost-minimising threshold under the repository\'s stated 1:5 ratio is **0.65, not 0.50**.]',

    'Selected rows, to make the trade-off concrete:',

    '| Threshold | Approve | Recall | Precision | Bad rate in approved book |',
    '| --- | --- | --- | --- | --- |',
    '| 0.20 | 21.8% | 96.0% | 9.9% | 1.48% |',
    '| 0.35 | 47.9% | 85.1% | 13.2% | 2.52% |',
    '| **0.50** (shipped) | **69.6%** | **67.8%** | **18.0%** | **3.74%** |',
    '| **0.65** (cost-optimal) | **85.2%** | **44.7%** | **24.4%** | **5.24%** |',
    '| 0.80 | 96.2% | 17.3% | 37.0% | 6.94% |',
    '| 0.90 | 99.8% | 1.5% | 59.6% | 7.97% |',

    '> The threshold is a **policy lever with a fifteen-fold range of business outcomes**, and it was left '
    'at a library default. Nothing in the repository indicates that 0.50 was chosen; it is simply what '
    '`model.predict()` does. §28.4 works through the consequences properly.',

    '[PB]',

    '## 26. Calibration — the central technical finding',

    '### 26.1 The evidence',

    '| Quantity | Value |',
    '| --- | --- |',
    '| Mean predicted probability on the test set | **0.3920** |',
    '| Observed default rate on the test set | **0.0807** |',
    '| Ratio | **4.86×** |',
    '| Brier score | 0.1838 |',
    '| Log loss | 0.5451 |',
    '| Score range | 0.0097 – 0.9381 |',
    '| Median score | 0.3626 |',
    '| SHAP base value (expected log-odds) | −0.5281 → p = **0.3709** |',

    'The last row is the cleanest statement of the problem. The SHAP expected value is the model\'s '
    'average output before any feature contribution: **the model\'s prior belief is that a typical '
    'applicant defaults with probability 0.371.** The true prior is 0.081.',

    '[FIG reports/figures_new/F08_calibration.png | **New analysis.** Left: a reliability diagram over ten '
    'quantile bins. A calibrated model lies on the diagonal; this one lies far below it everywhere — the '
    'top decile predicts 0.785 and delivers 0.280. Right: the distribution of scores, with the mean '
    'prediction, the true base rate and the 0.50 threshold marked. Nearly 40% of applicants score above '
    '0.50.]',

    '[TBL reports/tables/calibration_lightgbm_test.csv | **New analysis.** The reliability table behind '
    'the diagram: mean predicted probability against observed frequency in ten equal-sized bins. | 10 | '
    'mean_predicted,observed_frac_positive]',

    '### 26.2 Why this happens',

    'Not a bug — a direct and predictable consequence of `class_weight=\'balanced\'`. Weighting the '
    'positive class by 6.19 tells the optimiser that positives are 6.19× more common than they are; the '
    'fitted model is therefore calibrated to a synthetic population with roughly 33% defaults rather than '
    'the real 8%. Every model in this project carries the same distortion; LightGBM is simply the one '
    'that shipped.',

    'The transformation is monotone, so **ranking is entirely unaffected** — which is why the AUC is fine '
    'and why nothing in the project\'s evaluation caught it.',

    '### 26.3 New analysis: experiment E3 — what it costs and how to fix it',

    '[TBL reports/tables/experiment_calibration.csv | **Experiment E3, new analysis.** Four variants of '
    'the same LightGBM model on the same test partition. A: the shipped model. B: identical, without '
    'class weighting. C: the shipped model plus isotonic recalibration fitted on the validation set. D: '
    'the same with Platt scaling. | 4 | variant,test_auc,test_pr_auc,brier,logloss,mean_pred,calib_bias,'
    'recall_at_050,precision_at_050]',

    '[FIG reports/figures_new/F09_calibration_experiment.png | **New analysis.** Class weighting costs '
    'almost nothing in ranking power and multiplies the Brier score by 2.7. Post-hoc recalibration '
    'recovers the probability quality without touching the AUC.]',

    '| Variant | Test AUC | Brier | Mean prediction | Calibration bias |',
    '| --- | --- | --- | --- | --- |',
    '| **A** — as shipped (`class_weight=balanced`) | 0.77111 | 0.18381 | 0.3920 | **+0.3112** |',
    '| **B** — identical, no class weighting | 0.77041 | **0.06718** | 0.0803 | −0.0005 |',
    '| **C** — A + isotonic recalibration on validation | 0.77084 | 0.06734 | 0.0806 | −0.0002 |',
    '| **D** — A + Platt scaling on validation | 0.77111 | 0.06738 | 0.0805 | −0.0002 |',

    'Three conclusions follow, and they matter more than any other result in this report.',

    '1. **Class weighting bought nothing measurable in ranking.** 0.77111 versus 0.77041 — seven '
    'ten-thousandths, well inside the bootstrap interval. The weighting is not what makes this model good.',
    '2. **It cost a factor of 2.7 in Brier score** and turned the output from a probability into an '
    'uninterpretable monotone score.',
    '3. **The fix is free.** Platt scaling on the already-existing validation partition restores '
    'calibration (Brier 0.0674) while leaving AUC *identical to five decimal places*, because it is a '
    'monotone transformation. Isotonic regression does the same, at a small cost in PR-AUC (0.2531 → '
    '0.2444) from its step-function nature.',

    '### 26.4 The threshold consequence that must not be missed',

    'Variants B, C and D produce well-calibrated probabilities — and at a 0.50 threshold their recall '
    'collapses to 1.9%, 1.5% and 0.0% respectively, because almost no applicant genuinely has a 50% '
    'chance of default.',

    '! **This is not an argument against calibration. It is the proof that 0.50 was never a meaningful '
    'threshold.** The shipped model "works" at 0.50 only because its scores are inflated ~4.9×; the '
    'threshold and the miscalibration are cancelling each other out by accident. The correct construction '
    'is a calibrated probability plus an explicitly chosen cut-off — for this data, a calibrated model '
    'reproduces the shipped 30.4% rejection rate at a calibrated threshold of roughly **0.089** — the '
    'audit read this off the reliability table, where a raw score of 0.50 corresponds to an observed '
    'default frequency of 8.9%. That is a number a credit committee can actually reason about ("we '
    'decline applicants whose modelled probability of payment difficulty exceeds 9%") in a way that '
    '"0.50 on an uncalibrated score" never can be.',

    '### 26.5 Recommendation',

    '1. Fit `CalibratedClassifierCV(FrozenEstimator(model), method=\'sigmoid\')` on the validation '
    'partition and persist the wrapped estimator. Cost: three lines and no measurable AUC.',
    '2. Re-derive the operating threshold on the calibrated scale from the cost curve in §28.4.',
    '3. Report Brier score and a reliability diagram alongside AUC in every future evaluation.',
]
