"""Audit 12 - verify each documentation claim against the repository, and collect the
remaining EDA statistics quoted in the report."""
import json, re
import numpy as np, pandas as pd
from pathlib import Path

RAW = Path('data/raw/home-credit-default-risk')
TAB = Path('reports/tables'); EV = Path('reports/evidence')
df = pd.read_csv(RAW / 'application_train.csv')
checks = []


def chk(claim, source, verdict, evidence):
    checks.append({'documented_claim': claim, 'stated_in': source,
                   'verdict': verdict, 'repository_evidence': evidence})


chk('"307,511 clients"', 'README.md', 'CONFIRMED', f'application_train.csv has {len(df):,} rows')
chk('"122 variables in the main table + 7 relational tables"', 'README.md', 'CONFIRMED',
    f'{df.shape[1]} columns; 8 CSV tables total (7 besides application_train)')
chk('"92% non-default / 8% default"', 'README.md', 'CONFIRMED',
    f'{(df.TARGET==0).mean()*100:.2f}% / {(df.TARGET==1).mean()*100:.2f}%')
chk('Notebook list "01_EDA, 02_Preprocessing, 03_Modeling, 04_Results_Analysis"', 'README.md',
    'CONTRADICTED', 'the fourth notebook on disk is 04_SHAP_Interpretability.ipynb; '
    'no 04_Results_Analysis.ipynb exists')
chk('"Neural Networks (MLP)" among models tested', 'README.md §Phase 5', 'CONTRADICTED',
    'MLPClassifier is defined in src/modeling.py but never instantiated in any notebook; '
    'no MLP artefact exists in models/')
chk('"Ensembles (Stacking, Blending)" among models tested', 'README.md §Phase 5', 'CONTRADICTED',
    'no StackingClassifier / VotingClassifier appears in any notebook or module')
chk('Under-sampling "NearMiss, Tomek Links, ENN" used', 'README.md §Phase 4', 'PARTIALLY CONTRADICTED',
    'imported in 02_Preprocessing cell 2 but never called; only SMOTE was applied, and its '
    'output was never used for training')
chk('"Résultats seront disponibles après exécution"', 'README.md §Résultats', 'OUTDATED',
    'results exist in reports/results/ and are reproduced exactly by this audit; the README '
    'was never updated')
chk('"Only 01_EDA.ipynb exists; create 02/03/04 next"', 'PROJECT_SUMMARY.md', 'OUTDATED',
    'all four notebooks exist and have stored outputs')
chk('"04_Optimization.ipynb — hyper-parameter tuning"', 'QUICKSTART.md §Workflow', 'CONTRADICTED',
    'no such notebook; the tuning cell inside 03_Modeling raised ValueError on all 60 fits')
chk('"Optimisation d\'hyperparamètres" as a demonstrated skill', 'PROJECT_SUMMARY.md', 'CONTRADICTED',
    'RandomizedSearchCV failed with LightGBMError; the tuned model was never fitted')
chk('Success criterion "ROC-AUC > 0.75 on the test set"', 'PROJECT_SUMMARY.md', 'MET',
    'recomputed test ROC-AUC = 0.7711 for LightGBM')
chk('Success criterion "Recall > 60% for the positive class"', 'PROJECT_SUMMARY.md', 'MET',
    'recomputed test recall = 0.6778 at threshold 0.50')
chk('Success criterion "comparison of >= 5 algorithms"', 'PROJECT_SUMMARY.md', 'MET',
    'six models were fitted, scored and persisted')
chk('Success criterion "SHAP interpretability analysis"', 'PROJECT_SUMMARY.md', 'MET',
    '04_SHAP_Interpretability.ipynb ran TreeExplainer on 500 test rows')
chk('Success criterion "reproducible, industrialisable pipeline"', 'PROJECT_SUMMARY.md', 'NOT MET',
    'no saved preprocessing pipeline, no tests, no environment lock, no entry point; '
    'notebooks contain interleaved execution states')
chk('"RANDOM_STATE=42 partout" (everywhere)', 'PROJECT_SUMMARY.md', 'MOSTLY CONFIRMED',
    'seed 42 is set in all four notebooks and every model; but np.random.seed does not cover '
    'LightGBM/XGBoost thread scheduling, and no environment lock exists')
chk('"Les fichiers CSV sont dans .gitignore" (data not versioned)', 'PROJECT_SUMMARY.md', 'CONFIRMED but moot',
    '.gitignore excludes *.csv and models/*.joblib, yet there is no .git directory - '
    'the project was never placed under version control')
chk('Structure diagram names the project "copilote analytics project"', 'README.md, PROJECT_SUMMARY.md',
    'STALE PATH', 'notebook outputs embed the absolute path '
    'C:\\Users\\...\\Desktop\\copilote analytics project; the folder is now CreditRisk_ML_Project_Full')
chk('"Date de création: Janvier 2026"', 'PROJECT_SUMMARY.md', 'CORROBORATED',
    'notebooks/catboost_info/tmp carries an mtime of 2026-01-11 00:03, the only surviving '
    'original timestamp')
chk('"streamlit==1.29.0  # Optional: Dashboard (if needed)"', 'requirements.txt', 'UNUSED DEPENDENCY',
    'no streamlit import anywhere in the repository')
chk('GUIDE_INSTALLATION quotes "AUC ROC 0.7711, Recall 0.6778, Precision 0.1797, F1 0.28"',
    'GUIDE_INSTALLATION.md', 'CONFIRMED EXACTLY',
    'independently recomputed from best_model.joblib and X_test_scaled.csv to 16 decimal places')
chk('GUIDE_INSTALLATION says "pip install -r requirements.txt"', 'GUIDE_INSTALLATION.md',
    'INCONSISTENT', 'the same document ships requirements_share.txt and the installers use it; '
    'requirements.txt pins versions that conflict with the Python 3.13 kernel actually used')
chk('COMMANDS.md: "pytest tests/"', 'COMMANDS.md', 'CONTRADICTED',
    'there is no tests/ directory and no test function anywhere in the repository')
chk('COMMANDS.md reads data from data/raw/application_train.csv', 'COMMANDS.md', 'WRONG PATH',
    'the file actually lives at data/raw/home-credit-default-risk/application_train.csv')
chk('src/feature_engineering.py defines CREDIT_DURATION_YEARS = AMT_CREDIT/(AMT_ANNUITY*12+1)',
    'src/feature_engineering.py', 'DIVERGES FROM PIPELINE',
    '02_Preprocessing computes CREDIT_DURATION = AMT_CREDIT/(AMT_ANNUITY+1) - no /12 - so the '
    'shipped feature counts instalments, not years')
chk('src/data_processing.DataSplitter default split is 60/20/20', 'src/data_processing.py',
    'DIVERGES FROM PIPELINE', 'the notebook splits 70/15/15; config.py also declares 70/15/15')
chk('config.py MODEL_PARAMS (e.g. decision_tree min_samples_split=20)', 'config.py',
    'NEVER LOADED', 'config.py is imported by no notebook and no module; the notebooks hard-code '
    'their own hyper-parameters, which mostly - but not exactly - match')

c = pd.DataFrame(checks)
c.to_csv(TAB / 'documentation_vs_reality.csv', index=False)
print(f'{len(c)} documented claims checked')
print(c.verdict.value_counts().to_string())
print()
print(c[['documented_claim', 'verdict']].to_string(index=False))

# ---------------------------------------------------------------- EDA extras
extras = {
    'AMT_INCOME_TOTAL': dict(min=float(df.AMT_INCOME_TOTAL.min()), median=float(df.AMT_INCOME_TOTAL.median()),
                             mean=float(df.AMT_INCOME_TOTAL.mean()), max=float(df.AMT_INCOME_TOTAL.max()),
                             p99=float(df.AMT_INCOME_TOTAL.quantile(.99)),
                             skew=float(df.AMT_INCOME_TOTAL.skew())),
    'AMT_CREDIT': dict(min=float(df.AMT_CREDIT.min()), median=float(df.AMT_CREDIT.median()),
                       max=float(df.AMT_CREDIT.max()), skew=float(df.AMT_CREDIT.skew())),
    'AMT_ANNUITY': dict(missing=int(df.AMT_ANNUITY.isnull().sum()), median=float(df.AMT_ANNUITY.median()),
                        max=float(df.AMT_ANNUITY.max())),
    'CNT_CHILDREN': dict(max=int(df.CNT_CHILDREN.max()),
                         over5=int((df.CNT_CHILDREN > 5).sum())),
    'CNT_FAM_MEMBERS': dict(max=float(df.CNT_FAM_MEMBERS.max()), missing=int(df.CNT_FAM_MEMBERS.isnull().sum())),
    'DAYS_BIRTH_years': dict(min=float(-df.DAYS_BIRTH.max() / 365), max=float(-df.DAYS_BIRTH.min() / 365)),
    'age_default_rate': {str(k): float(v) for k, v in df.groupby(
        pd.cut(-df.DAYS_BIRTH / 365, [0, 25, 35, 45, 55, 65, 100],
               labels=['<25', '25-35', '35-45', '45-55', '55-65', '65+']))['TARGET'].mean().items()},
    'contract_type': {str(k): float(v) for k, v in df.groupby('NAME_CONTRACT_TYPE')['TARGET'].mean().items()},
    'education_default_rate': {str(k): float(v) for k, v in df.groupby('NAME_EDUCATION_TYPE')['TARGET'].mean().items()},
    'family_status_default_rate': {str(k): float(v) for k, v in df.groupby('NAME_FAMILY_STATUS')['TARGET'].mean().items()},
    'housing_default_rate': {str(k): float(v) for k, v in df.groupby('NAME_HOUSING_TYPE')['TARGET'].mean().items()},
    'income_type_default_rate': {str(k): float(v) for k, v in df.groupby('NAME_INCOME_TYPE')['TARGET'].agg(['mean', 'size']).apply(
        lambda r: r['mean'] if r['size'] > 100 else np.nan, axis=1).dropna().items()},
    'own_car_default_rate': {str(k): float(v) for k, v in df.groupby('FLAG_OWN_CAR')['TARGET'].mean().items()},
    'n_flag_document_cols': int(sum(1 for c_ in df.columns if c_.startswith('FLAG_DOCUMENT'))),
    'flag_document_3_rate': float(df.FLAG_DOCUMENT_3.mean()),
    'flag_mobil_constant': int(df.FLAG_MOBIL.nunique()),
    'high_corr_pairs_gt_0.8': None,
}
num = df.select_dtypes(include=[np.number]).drop(columns=['SK_ID_CURR', 'TARGET'])
cm = num.corr().abs()
np.fill_diagonal(cm.values, 0)
pairs = (cm.where(np.triu(np.ones(cm.shape), 1).astype(bool)).stack().sort_values(ascending=False))
extras['high_corr_pairs_gt_0.8'] = int((pairs > .8).sum())
extras['top_collinear_pairs'] = {f'{a} ~ {b}': round(float(v), 4) for (a, b), v in pairs.head(12).items()}
json.dump(extras, open(EV / 'eda_extras.json', 'w'), indent=2)
print('\nSelected EDA statistics:')
print(json.dumps(extras, indent=2)[:3000])
