"""Audit 5: subgroup / fairness analysis on the test split + scaler inversion."""
import numpy as np, pandas as pd, joblib, json
from pathlib import Path
from sklearn.metrics import roc_auc_score, confusion_matrix
OUT=Path('reports/evidence'); TAB=Path('reports/tables'); P=Path('data/processed')
X=pd.read_csv(P/'X_test_scaled.csv'); y=pd.read_csv(P/'y_test.csv')['TARGET'].values
d=np.load(OUT/'predicted_probabilities.npz'); p=d['lightgbm_test']
sc=joblib.load(P/'scaler.joblib')
print('scaler:', type(sc).__name__, 'n_features_in_', sc.n_features_in_)
print('scaler params: with_centering', sc.with_centering, 'with_scaling', sc.with_scaling, 'quantile_range', sc.quantile_range)

cols=X.columns.tolist()
def inv(col):
    i=cols.index(col)
    return X[col].values*sc.scale_[i]+sc.center_[i]

# recover raw values
gender_m = inv('CODE_GENDER_M').round().astype(int)
gender_unk = inv('CODE_GENDER_Unknown').round().astype(int)
age = inv('AGE_YEARS')           # DAYS_BIRTH/365 (positive, abs applied)
income = inv('AMT_INCOME_TOTAL')
credit = inv('AMT_CREDIT')
edu_high = inv('NAME_EDUCATION_TYPE_Higher education').round().astype(int)
married = inv('NAME_FAMILY_STATUS_Married').round().astype(int)
own_car = inv('FLAG_OWN_CAR').round().astype(int)
print('\nsanity: age min %.1f max %.1f mean %.1f' % (age.min(), age.max(), age.mean()))
print('income min %.0f max %.0f median %.0f' % (income.min(), income.max(), np.median(income)))
print('gender M count %d (%.1f%%), Unknown %d' % (gender_m.sum(), gender_m.mean()*100, gender_unk.sum()))

groups = {
 'Gender=M': gender_m==1, 'Gender=F': (gender_m==0)&(gender_unk==0),
 'Age<30': age<30, 'Age 30-45': (age>=30)&(age<45), 'Age 45-60': (age>=45)&(age<60), 'Age>=60': age>=60,
 'HigherEducation': edu_high==1, 'NotHigherEducation': edu_high==0,
 'Married': married==1, 'NotMarried': married==0,
 'OwnsCar': own_car==1, 'NoCar': own_car==0,
 'Income<=median': income<=np.median(income), 'Income>median': income>np.median(income),
}
rows=[]
thr=0.5
for g,mask in groups.items():
    if mask.sum()<50: continue
    yh=(p[mask]>=thr).astype(int); yy=y[mask]
    tn,fp,fn,tp=confusion_matrix(yy,yh,labels=[0,1]).ravel()
    rows.append(dict(group=g, n=int(mask.sum()), actual_default_rate=float(yy.mean()),
        mean_pred_prob=float(p[mask].mean()), auc=float(roc_auc_score(yy,p[mask])) if len(set(yy))>1 else np.nan,
        rejection_rate=float(yh.mean()),                 # = selection rate for "predicted default"
        TPR_recall=tp/max(tp+fn,1), FPR=fp/max(fp+tn,1),
        precision=tp/max(tp+fp,1), FNR=fn/max(tp+fn,1)))
f=pd.DataFrame(rows); f.to_csv(TAB/'fairness_subgroups_test.csv', index=False)
print('\n=== Subgroup performance & selection rates (threshold 0.50, LightGBM, test set) ===')
print(f.round(4).to_string(index=False))

# disparate impact ratios
def ratio(a,b,col='rejection_rate'):
    va=f.loc[f.group==a,col].values[0]; vb=f.loc[f.group==b,col].values[0]
    return va, vb, va/vb
for pair in [('Gender=M','Gender=F'),('Age<30','Age>=60'),('NotHigherEducation','HigherEducation')]:
    va,vb,r=ratio(*pair)
    print(f'\nRejection-rate ratio {pair[0]} vs {pair[1]}: {va:.4f} / {vb:.4f} = {r:.3f}')
    ta,tb,rt=ratio(*pair,col='actual_default_rate')
    print(f'  actual default rate      : {ta:.4f} vs {tb:.4f} (ratio {rt:.3f})')
    aa,ab,_=ratio(*pair,col='FPR'); print(f'  FPR (equalised-odds gap) : {aa:.4f} vs {ab:.4f} (gap {aa-ab:+.4f})')
    ra,rb,_=ratio(*pair,col='TPR_recall'); print(f'  TPR (equalised-odds gap) : {ra:.4f} vs {rb:.4f} (gap {ra-rb:+.4f})')

json.dump({'groups':rows}, open(OUT/'fairness.json','w'), indent=2, default=float)
