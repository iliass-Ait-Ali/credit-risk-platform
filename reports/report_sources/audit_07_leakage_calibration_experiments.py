"""Audit 7 - controlled experiments performed FOR THE REPORT (not part of the original project).

E1  Quantify the pre-split imputation/encoding leakage.
E2  Rebuild a leakage-free pipeline and retrain the winning model to measure the real impact.
E3  Measure the calibration damage caused by class_weight='balanced' and repair it.
E4  Compare SMOTE-balanced training against class_weight on identical features.
The original repository is not modified; everything is written under reports/.
"""
import json, time, warnings
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             log_loss, recall_score, precision_score, f1_score, accuracy_score)
from sklearn.calibration import CalibratedClassifierCV
import lightgbm as lgb
warnings.filterwarnings('ignore')

RS = 42
RAW = Path('data/raw/home-credit-default-risk')
TAB = Path('reports/tables'); EV = Path('reports/evidence')
out = {}

print('=' * 78); print('Loading application_train.csv'); print('=' * 78)
df0 = pd.read_csv(RAW / 'application_train.csv')

# ---------------------------------------------------------------- E1 leakage magnitude
print('\n[E1] Magnitude of the statistics leaked by imputing before the split')
y_all = df0['TARGET']
idx_tr, idx_tmp = train_test_split(df0.index, test_size=0.30, random_state=RS, stratify=y_all)
num_cols = df0.select_dtypes(include=['int64', 'float64']).columns.drop(['TARGET', 'SK_ID_CURR'])
rows = []
for c in num_cols:
    m_all = df0[c].median(); m_tr = df0.loc[idx_tr, c].median()
    if pd.isna(m_all) or pd.isna(m_tr):
        continue
    denom = abs(m_all) if abs(m_all) > 1e-12 else 1.0
    rows.append({'column': c, 'median_full_data': m_all, 'median_train_only': m_tr,
                 'abs_diff': abs(m_all - m_tr), 'rel_diff_pct': abs(m_all - m_tr) / denom * 100,
                 'missing_pct': df0[c].isnull().mean() * 100})
lk = pd.DataFrame(rows).sort_values('rel_diff_pct', ascending=False)
lk.to_csv(TAB / 'leakage_median_shift.csv', index=False)
print(lk.head(10).round(4).to_string(index=False))
print(f'columns whose median moves by >1%% : {(lk.rel_diff_pct > 1).sum()} / {len(lk)}')
print(f'max relative median shift          : {lk.rel_diff_pct.max():.4f}%%')
out['E1'] = {'n_numeric': int(len(lk)), 'max_rel_median_shift_pct': float(lk.rel_diff_pct.max()),
             'n_cols_shift_gt_1pct': int((lk.rel_diff_pct > 1).sum())}

# category-set leakage: does any category appear only outside the train fold?
cat_cols = df0.select_dtypes(include='object').columns.tolist()
cat_leak = []
for c in cat_cols:
    s_all = set(df0[c].dropna().unique()); s_tr = set(df0.loc[idx_tr, c].dropna().unique())
    cat_leak.append({'column': c, 'n_categories_full': len(s_all), 'n_categories_train': len(s_tr),
                     'unseen_in_train': sorted(s_all - s_tr)})
cl = pd.DataFrame(cat_leak)
cl.to_csv(TAB / 'leakage_unseen_categories.csv', index=False)
print('\ncategories present in the full data but absent from a 70% train draw:')
print(cl[cl.unseen_in_train.map(len) > 0].to_string(index=False) or '  (none)')
out['E1']['cols_with_unseen_categories'] = int((cl.unseen_in_train.map(len) > 0).sum())


# ------------------------------------------------- shared preprocessing implementation
def preprocess(df, fit_index=None):
    """Reproduces 02_Preprocessing. fit_index=None -> statistics from the whole frame
    (the ORIGINAL behaviour). fit_index=<train idx> -> leakage-free behaviour."""
    d = df.copy()
    fit = d if fit_index is None else d.loc[fit_index]
    miss = fit.isnull().mean() * 100
    drop = miss[miss > 60].index.tolist()
    d = d.drop(columns=drop)
    fit = d if fit_index is None else d.loc[fit_index]
    nums = [c for c in d.select_dtypes(include=['int64', 'float64']).columns
            if c not in ('TARGET', 'SK_ID_CURR')]
    cats = d.select_dtypes(include='object').columns.tolist()
    for c in nums:
        if d[c].isnull().any():
            d[c] = d[c].fillna(fit[c].median())
    for c in cats:
        if d[c].isnull().any():
            d[c] = d[c].fillna('Unknown')
    # DAYS_EMPLOYED anomaly
    AN = 365243
    d['DAYS_EMPLOYED_ANOMALY'] = (d['DAYS_EMPLOYED'] == AN).astype(int)
    med = fit.loc[fit['DAYS_EMPLOYED'] != AN, 'DAYS_EMPLOYED'].median()
    d['DAYS_EMPLOYED'] = d['DAYS_EMPLOYED'].replace(AN, med)
    for c in [c for c in d.columns if c.startswith('DAYS_') and c != 'DAYS_EMPLOYED_ANOMALY']:
        d[c] = d[c].abs()
    for c in cats:
        d[c] = d[c].replace('XNA', 'Unknown')
    fit = d if fit_index is None else d.loc[fit_index]
    binary = [c for c in cats if fit[c].nunique() == 2]
    low = [c for c in cats if 2 < fit[c].nunique() <= 10]
    high = [c for c in cats if fit[c].nunique() > 10]
    for c in binary + high:
        le = LabelEncoder().fit(fit[c].astype(str))
        classes = set(le.classes_)
        d[c] = le.transform(d[c].astype(str).where(d[c].astype(str).isin(classes), le.classes_[0]))
    d = pd.get_dummies(d, columns=low, drop_first=True, dtype=int)
    d['CREDIT_INCOME_RATIO'] = d.AMT_CREDIT / (d.AMT_INCOME_TOTAL + 1)
    d['ANNUITY_INCOME_RATIO'] = d.AMT_ANNUITY / (d.AMT_INCOME_TOTAL + 1)
    d['PAYMENT_RATE'] = d.AMT_ANNUITY / (d.AMT_CREDIT + 1)
    d['CREDIT_DURATION'] = d.AMT_CREDIT / (d.AMT_ANNUITY + 1)
    d['AGE_YEARS'] = d.DAYS_BIRTH / 365
    d['EMPLOYED_LIFE_RATIO'] = d.DAYS_EMPLOYED / (d.DAYS_BIRTH + 1)
    ext = [c for c in d.columns if 'EXT_SOURCE' in c]
    d['EXT_SOURCE_MEAN'] = d[ext].mean(axis=1)
    d['EXT_SOURCE_STD'] = d[ext].std(axis=1)
    d['EXT_SOURCE_PROD'] = d[ext].prod(axis=1)
    doc = [c for c in d.columns if c.startswith('FLAG_DOCUMENT')]
    d['DOCUMENTS_PROVIDED_RATIO'] = d[doc].sum(axis=1) / len(doc)
    d['CHILDREN_RATIO'] = d.CNT_CHILDREN / (d.CNT_FAM_MEMBERS + 1)
    X = d.drop(columns=['TARGET', 'SK_ID_CURR']).replace([np.inf, -np.inf], np.nan).fillna(0)
    return X, d['TARGET']


LGB = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
           colsample_bytree=0.8, class_weight='balanced', random_state=RS, verbose=-1)


def run(tag, fit_index):
    X, y = preprocess(df0, fit_index)
    # LightGBM rejects ',', '/', ' ' etc. in feature names (the very error that made the
    # original 03_Modeling hyper-parameter search fail); sanitise as notebook 03 does.
    X.columns = X.columns.str.replace(r'[^A-Za-z0-9_]', '_', regex=True)
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, random_state=RS, stratify=y)
    Xv, Xte, yv, yte = train_test_split(Xtmp, ytmp, test_size=0.50, random_state=RS, stratify=ytmp)
    sc = RobustScaler().fit(Xtr)
    Xtr = pd.DataFrame(sc.transform(Xtr), columns=X.columns)
    Xv = pd.DataFrame(sc.transform(Xv), columns=X.columns)
    Xte = pd.DataFrame(sc.transform(Xte), columns=X.columns)
    t0 = time.time(); m = lgb.LGBMClassifier(**LGB).fit(Xtr, ytr); el = time.time() - t0
    pv, pt = m.predict_proba(Xv)[:, 1], m.predict_proba(Xte)[:, 1]
    r = dict(variant=tag, n_features=X.shape[1], fit_seconds=round(el, 2),
             val_auc=roc_auc_score(yv, pv), test_auc=roc_auc_score(yte, pt),
             test_pr_auc=average_precision_score(yte, pt),
             test_recall=recall_score(yte, (pt >= .5).astype(int)),
             test_precision=precision_score(yte, (pt >= .5).astype(int)),
             test_brier=brier_score_loss(yte, pt), test_logloss=log_loss(yte, pt),
             mean_pred=pt.mean(), base_rate=yte.mean())
    return r, (m, Xtr, ytr, Xv, yv, Xte, yte)


print('\n[E2] Original (statistics fitted on 100% of the data) vs leakage-free pipeline')
r_orig, pack_orig = run('ORIGINAL: impute/encode before split', None)
r_free, pack_free = run('LEAKAGE-FREE: impute/encode on train only', idx_tr)
e2 = pd.DataFrame([r_orig, r_free])
e2.to_csv(TAB / 'experiment_leakage_free_retrain.csv', index=False)
print(e2.round(5).to_string(index=False))
print(f"delta test AUC = {r_free['test_auc'] - r_orig['test_auc']:+.5f}")
out['E2'] = {'original': r_orig, 'leakage_free': r_free,
             'delta_test_auc': float(r_free['test_auc'] - r_orig['test_auc'])}

# ---------------------------------------------------------------- E3 calibration
print('\n[E3] Calibration: class_weight="balanced" vs unweighted vs post-hoc calibration')
m0, Xtr, ytr, Xv, yv, Xte, yte = pack_orig
rows = []


def score(tag, p):
    rows.append(dict(variant=tag, test_auc=roc_auc_score(yte, p), test_pr_auc=average_precision_score(yte, p),
                     brier=brier_score_loss(yte, p), logloss=log_loss(yte, p),
                     mean_pred=p.mean(), base_rate=yte.mean(),
                     calib_bias=p.mean() - yte.mean(),
                     recall_at_050=recall_score(yte, (p >= .5).astype(int)),
                     precision_at_050=precision_score(yte, (p >= .5).astype(int), zero_division=0),
                     accuracy_at_050=accuracy_score(yte, (p >= .5).astype(int))))


score('A: class_weight=balanced (the shipped model)', m0.predict_proba(Xte)[:, 1])
m1 = lgb.LGBMClassifier(**{**LGB, 'class_weight': None}).fit(Xtr, ytr)
score('B: identical model, no class weighting', m1.predict_proba(Xte)[:, 1])
from sklearn.frozen import FrozenEstimator
cal_iso = CalibratedClassifierCV(FrozenEstimator(m0), method='isotonic').fit(Xv, yv)
score('C: A + isotonic recalibration on validation', cal_iso.predict_proba(Xte)[:, 1])
cal_sig = CalibratedClassifierCV(FrozenEstimator(m0), method='sigmoid').fit(Xv, yv)
score('D: A + Platt/sigmoid recalibration on validation', cal_sig.predict_proba(Xte)[:, 1])
e3 = pd.DataFrame(rows); e3.to_csv(TAB / 'experiment_calibration.csv', index=False)
print(e3.round(5).to_string(index=False))
out['E3'] = e3.to_dict('records')

# ---------------------------------------------------------------- E4 SMOTE vs class weight
print('\n[E4] SMOTE-balanced training set vs class_weight, identical features/hyper-parameters')
from imblearn.over_sampling import SMOTE
t0 = time.time(); Xb, yb = SMOTE(random_state=RS).fit_resample(Xtr, ytr); sm_t = time.time() - t0
print(f'   SMOTE produced {len(yb):,} rows in {sm_t:.1f}s ({(yb==1).sum():,} positives)')
rows4 = []
for tag, Xf, yf, params in [
        ('class_weight=balanced, original train', Xtr, ytr, LGB),
        ('SMOTE-balanced train, no class weight', Xb, yb, {**LGB, 'class_weight': None}),
        ('SMOTE-balanced train + class weight', Xb, yb, LGB)]:
    t0 = time.time(); m = lgb.LGBMClassifier(**params).fit(Xf, yf); el = time.time() - t0
    p = m.predict_proba(Xte)[:, 1]
    rows4.append(dict(variant=tag, n_train=len(yf), fit_seconds=round(el, 1),
                      test_auc=roc_auc_score(yte, p), test_pr_auc=average_precision_score(yte, p),
                      brier=brier_score_loss(yte, p), mean_pred=p.mean(),
                      recall_at_050=recall_score(yte, (p >= .5).astype(int)),
                      precision_at_050=precision_score(yte, (p >= .5).astype(int), zero_division=0)))
    print('   ', rows4[-1])
e4 = pd.DataFrame(rows4); e4.to_csv(TAB / 'experiment_smote_vs_classweight.csv', index=False)
out['E4'] = rows4

json.dump(out, open(EV / 'experiments.json', 'w'), indent=2, default=float)
print('\nAll experiment tables written to reports/tables/')
