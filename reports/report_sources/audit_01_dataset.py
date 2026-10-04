"""Audit 1: forensic verification of the raw dataset (read-only)."""
import pandas as pd, numpy as np, json, hashlib, os
from pathlib import Path
RAW = Path('data/raw/home-credit-default-risk')
OUT = Path('reports/evidence'); OUT.mkdir(parents=True, exist_ok=True)

rep = {}
# --- 1. all raw tables: shape + columns (chunked count for big files)
tables = {}
for f in sorted(RAW.glob('*.csv')):
    # read header only + count rows cheaply
    try:
        head = pd.read_csv(f, nrows=5)
    except UnicodeDecodeError:
        head = pd.read_csv(f, nrows=5, encoding='latin-1')
    n = sum(1 for _ in open(f, 'rb')) - 1
    tables[f.name] = {'rows_approx_lines': n, 'cols': head.shape[1],
                      'columns': head.columns.tolist(),
                      'size_bytes': f.stat().st_size}
    print(f"{f.name:42s} lines={n:>10,} cols={head.shape[1]}")
rep['raw_tables'] = tables

# --- 2. application_train deep dive
df = pd.read_csv(RAW/'application_train.csv')
print('\napplication_train shape', df.shape)
rep['app_train'] = {
 'shape': list(df.shape),
 'dtypes': {str(k): int(v) for k, v in df.dtypes.value_counts().items()},
 'duplicated_rows': int(df.duplicated().sum()),
 'duplicated_ids': int(df['SK_ID_CURR'].duplicated().sum()),
 'target_counts': {str(k): int(v) for k, v in df['TARGET'].value_counts().items()},
 'target_rate': float(df['TARGET'].mean()),
 'imbalance_ratio': float((df.TARGET==0).sum()/(df.TARGET==1).sum()),
 'memory_mb': float(df.memory_usage(deep=True).sum()/1024**2),
 'n_cols_with_missing': int((df.isnull().sum()>0).sum()),
 'total_missing_cells': int(df.isnull().sum().sum()),
 'pct_missing_overall': float(df.isnull().sum().sum()/(df.shape[0]*df.shape[1])*100),
}
print(json.dumps(rep['app_train'], indent=2))

# missing table
miss = pd.DataFrame({'column': df.columns,
                     'dtype': df.dtypes.astype(str).values,
                     'missing': df.isnull().sum().values,
                     'missing_pct': (df.isnull().sum()/len(df)*100).values,
                     'nunique': [df[c].nunique() for c in df.columns]})
miss.sort_values('missing_pct', ascending=False).to_csv(OUT/'app_train_missing_profile.csv', index=False)
print('cols >60% missing:', int((miss.missing_pct>60).sum()))
print('cols >50% missing:', int((miss.missing_pct>50).sum()))
rep['app_train']['cols_gt_60pct_missing'] = int((miss.missing_pct>60).sum())
rep['app_train']['cols_gt_50pct_missing'] = int((miss.missing_pct>50).sum())

# numeric describe
df.describe().T.to_csv(OUT/'app_train_numeric_describe.csv')
# categorical profile
cat = df.select_dtypes(include='object')
catrows=[]
for c in cat.columns:
    vc = df[c].value_counts(dropna=False)
    catrows.append({'column': c, 'nunique': df[c].nunique(), 'missing': int(df[c].isnull().sum()),
                    'top': str(vc.index[0]), 'top_freq': int(vc.iloc[0]),
                    'all_categories': ' | '.join(map(str, vc.index[:60]))})
pd.DataFrame(catrows).to_csv(OUT/'app_train_categorical_profile.csv', index=False)

# DAYS_EMPLOYED anomaly
an = int((df.DAYS_EMPLOYED==365243).sum())
rep['days_employed_anomaly'] = {'count': an, 'pct': float(an/len(df)*100),
    'default_rate_anomaly': float(df.loc[df.DAYS_EMPLOYED==365243,'TARGET'].mean()),
    'default_rate_normal': float(df.loc[df.DAYS_EMPLOYED!=365243,'TARGET'].mean()),
    'min': float(df.DAYS_EMPLOYED.min()), 'max': float(df.DAYS_EMPLOYED.max())}
print('\nDAYS_EMPLOYED anomaly:', rep['days_employed_anomaly'])

# CODE_GENDER XNA
rep['code_gender'] = {str(k): int(v) for k,v in df.CODE_GENDER.value_counts().items()}
rep['gender_default_rate'] = {str(k): float(v) for k,v in df.groupby('CODE_GENDER')['TARGET'].mean().items()}
print('gender:', rep['code_gender'], rep['gender_default_rate'])

# EXT_SOURCE correlations
ext = ['EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3']
rep['ext_source'] = {c: {'missing_pct': float(df[c].isnull().mean()*100),
                         'corr_target': float(df[[c,'TARGET']].corr().iloc[0,1]),
                         'mean': float(df[c].mean()), 'std': float(df[c].std())} for c in ext}
print('ext_source:', json.dumps(rep['ext_source'], indent=2))

# top absolute correlations with target
num = df.select_dtypes(include=[np.number]).drop(columns=['SK_ID_CURR'])
corr = num.corr()['TARGET'].drop('TARGET').sort_values()
corr.to_frame('corr_with_target').to_csv(OUT/'app_train_target_correlations.csv')
rep['top_neg_corr'] = corr.head(15).round(4).to_dict()
rep['top_pos_corr'] = corr.tail(15).round(4).to_dict()
print('\nTop negative corr:', corr.head(10).round(4).to_dict())
print('Top positive corr:', corr.tail(10).round(4).to_dict())

json.dump(rep, open(OUT/'dataset_forensics.json','w'), indent=2)
print('\nSaved reports/evidence/dataset_forensics.json')
