"""Audit 8 - build a complete data dictionary for application_train.csv, joining
the Kaggle column descriptions with observed statistics AND the fate of each
column in this project's own pipeline (dropped / imputed / encoded / engineered)."""
import json
import numpy as np, pandas as pd
from pathlib import Path

RAW = Path('data/raw/home-credit-default-risk')
TAB = Path('reports/tables')
df = pd.read_csv(RAW / 'application_train.csv')
desc = pd.read_csv(RAW / 'HomeCredit_columns_description.csv', encoding='latin-1')
desc = desc[desc.Table.str.contains('application')][['Row', 'Description', 'Special']]
desc = desc.rename(columns={'Row': 'variable'}).drop_duplicates('variable')

feat_names = json.load(open('data/features/feature_names.json'))
DROPPED_60 = ['COMMONAREA_MEDI', 'COMMONAREA_MODE', 'COMMONAREA_AVG', 'NONLIVINGAPARTMENTS_MODE',
              'NONLIVINGAPARTMENTS_MEDI', 'NONLIVINGAPARTMENTS_AVG', 'FONDKAPREMONT_MODE',
              'LIVINGAPARTMENTS_AVG', 'LIVINGAPARTMENTS_MEDI', 'LIVINGAPARTMENTS_MODE',
              'FLOORSMIN_MEDI', 'FLOORSMIN_MODE', 'FLOORSMIN_AVG', 'YEARS_BUILD_MODE',
              'YEARS_BUILD_MEDI', 'YEARS_BUILD_AVG', 'OWN_CAR_AGE']
BINARY_LE = ['NAME_CONTRACT_TYPE', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY']
HIGH_LE = ['OCCUPATION_TYPE', 'ORGANIZATION_TYPE']
ONEHOT = ['CODE_GENDER', 'NAME_TYPE_SUITE', 'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE',
          'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'WEEKDAY_APPR_PROCESS_START',
          'HOUSETYPE_MODE', 'WALLSMATERIAL_MODE', 'EMERGENCYSTATE_MODE']
DAYS_ABS = [c for c in df.columns if c.startswith('DAYS_')]

imp = json.load(open('reports/results/interpretability_summary.json'))
fi = pd.read_csv('reports/results/feature_importance.csv').set_index('feature')['importance']
sh = pd.read_csv('reports/results/shap_feature_importance.csv').set_index('feature')['shap_importance']

rows = []
for c in df.columns:
    s = df[c]
    is_num = s.dtype != object
    role = ('target' if c == 'TARGET' else 'identifier' if c == 'SK_ID_CURR' else 'feature')
    if c in DROPPED_60:
        fate = 'DROPPED (>60% missing)'
    elif c == 'TARGET':
        fate = 'TARGET (label)'
    elif c == 'SK_ID_CURR':
        fate = 'DROPPED (identifier, removed before modelling)'
    elif c in BINARY_LE:
        fate = 'LabelEncoded (binary 0/1)'
    elif c in HIGH_LE:
        fate = 'LabelEncoded (high cardinality >10)'
    elif c in ONEHOT:
        n = len([f for f in feat_names if f.startswith(c + '_')])
        fate = f'One-hot encoded, drop_first -> {n} dummy columns'
    else:
        fate = 'kept as numeric'
    tr = []
    if s.isnull().any() and c not in DROPPED_60 and c not in (BINARY_LE + HIGH_LE + ONEHOT):
        tr.append('median imputation')
    if s.isnull().any() and c in (BINARY_LE + HIGH_LE + ONEHOT):
        tr.append("filled with 'Unknown'")
    if c in DAYS_ABS and c in feat_names:
        tr.append('abs() sign flip')
    if c == 'DAYS_EMPLOYED':
        tr.append('365243 -> train median; DAYS_EMPLOYED_ANOMALY flag created')
    if c in ('CODE_GENDER', 'ORGANIZATION_TYPE'):
        tr.append("'XNA' -> 'Unknown'")
    if c in feat_names or c in ONEHOT:
        tr.append('RobustScaler')
    r = {
        'variable': c,
        'role': role,
        'pandas_dtype': str(s.dtype),
        'logical_type': ('binary flag' if is_num and s.dropna().isin([0, 1]).all() and s.nunique() <= 2
                         else 'numeric' if is_num else 'categorical'),
        'n_unique': int(s.nunique()),
        'missing': int(s.isnull().sum()),
        'missing_pct': round(s.isnull().mean() * 100, 3),
        'min': round(float(s.min()), 4) if is_num else '',
        'median': round(float(s.median()), 4) if is_num else '',
        'mean': round(float(s.mean()), 4) if is_num else '',
        'max': round(float(s.max()), 4) if is_num else '',
        'std': round(float(s.std()), 4) if is_num else '',
        'top_category': '' if is_num else str(s.mode().iloc[0]),
        'corr_with_TARGET': (round(float(df[[c, 'TARGET']].corr().iloc[0, 1]), 4)
                             if is_num and c != 'TARGET' else ''),
        'project_fate': fate,
        'transformations_applied': '; '.join(tr) if tr else 'none',
        'lgbm_gain_importance': int(fi.get(c, 0)),
        'shap_mean_abs': round(float(sh.get(c, np.nan)), 5) if c in sh.index else '',
    }
    rows.append(r)

dd = pd.DataFrame(rows).merge(desc, on='variable', how='left')
dd['Description'] = dd['Description'].fillna('(no Kaggle description supplied)')
dd = dd[['variable', 'role', 'logical_type', 'pandas_dtype', 'Description', 'Special', 'n_unique',
         'missing', 'missing_pct', 'min', 'median', 'mean', 'max', 'std', 'top_category',
         'corr_with_TARGET', 'project_fate', 'transformations_applied',
         'lgbm_gain_importance', 'shap_mean_abs']]
dd.to_csv(TAB / 'data_dictionary_application_train.csv', index=False, encoding='utf-8')
print(f'wrote data dictionary: {dd.shape[0]} variables x {dd.shape[1]} attributes')
print(dd.project_fate.value_counts().to_string())

# engineered feature dictionary
eng = [
    ('DAYS_EMPLOYED_ANOMALY', 'binary flag', '1 when DAYS_EMPLOYED == 365243 (the sentinel used for '
     'pensioners/unemployed), 0 otherwise', '02_Preprocessing cell 12'),
    ('CREDIT_INCOME_RATIO', 'ratio', 'AMT_CREDIT / (AMT_INCOME_TOTAL + 1) - loan size relative to income',
     '02_Preprocessing cell 20'),
    ('ANNUITY_INCOME_RATIO', 'ratio', 'AMT_ANNUITY / (AMT_INCOME_TOTAL + 1) - debt-service-to-income',
     '02_Preprocessing cell 20'),
    ('PAYMENT_RATE', 'ratio', 'AMT_ANNUITY / (AMT_CREDIT + 1) - instalment as a share of principal; '
     'inverse proxy for tenor', '02_Preprocessing cell 20'),
    ('CREDIT_DURATION', 'ratio', 'AMT_CREDIT / (AMT_ANNUITY + 1) - implied number of instalments '
     '(NOT years: no /12 term, unlike src/feature_engineering.py)', '02_Preprocessing cell 20'),
    ('AGE_YEARS', 'numeric', 'DAYS_BIRTH / 365 after abs(); age in years', '02_Preprocessing cell 20'),
    ('EMPLOYED_LIFE_RATIO', 'ratio', 'DAYS_EMPLOYED / (DAYS_BIRTH + 1) - share of life spent in the '
     'current job', '02_Preprocessing cell 20'),
    ('EXT_SOURCE_MEAN', 'aggregate', 'row-wise mean of EXT_SOURCE_1..3 (after median imputation)',
     '02_Preprocessing cell 20'),
    ('EXT_SOURCE_STD', 'aggregate', 'row-wise std of EXT_SOURCE_1..3 - disagreement between bureaux',
     '02_Preprocessing cell 20'),
    ('EXT_SOURCE_PROD', 'aggregate', 'row-wise product of EXT_SOURCE_1..3', '02_Preprocessing cell 20'),
    ('DOCUMENTS_PROVIDED_RATIO', 'ratio', 'sum(FLAG_DOCUMENT_2..21) / 20', '02_Preprocessing cell 20'),
    ('CHILDREN_RATIO', 'ratio', 'CNT_CHILDREN / (CNT_FAM_MEMBERS + 1)', '02_Preprocessing cell 20'),
]
e = pd.DataFrame(eng, columns=['feature', 'type', 'definition', 'created_in'])
e['lgbm_gain_importance'] = [int(fi.get(f, 0)) for f in e.feature]
e['lgbm_rank'] = [int(fi.index.get_loc(f)) + 1 if f in fi.index else -1 for f in e.feature]
e['shap_mean_abs'] = [round(float(sh.get(f, np.nan)), 5) if f in sh.index else '' for f in e.feature]
e['shap_rank'] = [int(sh.index.get_loc(f)) + 1 if f in sh.index else -1 for f in e.feature]
e.to_csv(TAB / 'engineered_features_dictionary.csv', index=False)
print('\nEngineered features and their model importance:')
print(e[['feature', 'lgbm_gain_importance', 'lgbm_rank', 'shap_mean_abs', 'shap_rank']].to_string(index=False))

# how much of the model's total importance comes from engineered features?
tot = fi.sum()
eng_share = fi[fi.index.isin(e.feature)].sum() / tot * 100
print(f'\nEngineered features account for {eng_share:.1f}% of total LightGBM gain importance '
      f'({len(e)} of {len(feat_names)} features = {len(e)/len(feat_names)*100:.1f}% of the feature count).')

# multi-table coverage: which of the 8 raw tables are actually used?
used = {'application_train.csv': 'YES - the only table read by any notebook',
        'application_test.csv': 'NO - present on disk, never loaded by any notebook or src module',
        'bureau.csv': 'NO - a loader exists (DataLoader.load_bureau_data) but is never called',
        'bureau_balance.csv': 'NO', 'credit_card_balance.csv': 'NO',
        'installments_payments.csv': 'NO', 'POS_CASH_balance.csv': 'NO',
        'previous_application.csv': 'NO', 'sample_submission.csv': 'NO'}
u = pd.DataFrame([{'table': k, 'used_by_pipeline': v} for k, v in used.items()])
u.to_csv(TAB / 'raw_table_usage.csv', index=False)
print('\n' + u.to_string(index=False))
