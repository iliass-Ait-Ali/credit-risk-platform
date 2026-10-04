"""Audit 3: independently re-evaluate every saved model on the saved val/test splits."""
import joblib, json, numpy as np, pandas as pd, warnings, time
from pathlib import Path
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
    balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    log_loss, brier_score_loss, roc_curve, precision_recall_curve)
warnings.filterwarnings('ignore')
P = Path('data/processed'); OUT = Path('reports/evidence'); TAB = Path('reports/tables')

print('loading splits...')
X_val = pd.read_csv(P/'X_val_scaled.csv'); y_val = pd.read_csv(P/'y_val.csv')['TARGET']
X_test = pd.read_csv(P/'X_test_scaled.csv'); y_test = pd.read_csv(P/'y_test.csv')['TARGET']
print('val', X_val.shape, 'test', X_test.shape)
print('val default rate %.4f  test default rate %.4f' % (y_val.mean(), y_test.mean()))

models = {f.stem: joblib.load(f) for f in sorted(Path('models').glob('*.joblib')) if f.stem!='best_model'}

def metrics(y, p, thr=0.5):
    yh = (p>=thr).astype(int)
    tn,fp,fn,tp = confusion_matrix(y, yh).ravel()
    return dict(roc_auc=roc_auc_score(y,p), pr_auc=average_precision_score(y,p),
        accuracy=accuracy_score(y,yh), balanced_accuracy=balanced_accuracy_score(y,yh),
        precision=precision_score(y,yh,zero_division=0), recall=recall_score(y,yh,zero_division=0),
        f1=f1_score(y,yh,zero_division=0), specificity=tn/(tn+fp),
        log_loss=log_loss(y,np.clip(p,1e-9,1-1e-9)), brier=brier_score_loss(y,p),
        TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))

rows=[]; probs={}
for name, m in models.items():
    t0=time.time()
    pv = m.predict_proba(X_val)[:,1]; pt = m.predict_proba(X_test)[:,1]
    probs[name]={'val':pv,'test':pt}
    r={'model':name, 'predict_seconds': round(time.time()-t0,2)}
    for split,(y,p) in {'val':(y_val,pv),'test':(y_test,pt)}.items():
        for k,v in metrics(y,p).items(): r[f'{split}_{k}']=v
    rows.append(r)
    print(f"{name:22s} val_auc={r['val_roc_auc']:.4f} test_auc={r['test_roc_auc']:.4f} "
          f"test_recall={r['test_recall']:.4f} test_prec={r['test_precision']:.4f} test_pr_auc={r['test_pr_auc']:.4f}")

res = pd.DataFrame(rows).sort_values('test_roc_auc', ascending=False)
res.to_csv(TAB/'recomputed_metrics_all_models.csv', index=False)
np.savez_compressed(OUT/'predicted_probabilities.npz',
                    **{f'{k}_{s}':v for k,d in probs.items() for s,v in d.items()},
                    y_val=y_val.values, y_test=y_test.values)

print('\n--- comparison with recorded model_comparison_results.csv (validation) ---')
rec = pd.read_csv('reports/results/model_comparison_results.csv')
key = {'Logistic Regression':'logistic_regression','Decision Tree':'decision_tree',
       'Random Forest':'random_forest','XGBoost':'xgboost','LightGBM':'lightgbm','CatBoost':'catboost'}
cmp=[]
for _,r in rec.iterrows():
    k=key[r['Model']]; mine=res[res.model==k].iloc[0]
    cmp.append({'model':r['Model'],'recorded_val_auc':r['Val_AUC'],'recomputed_val_auc':mine['val_roc_auc'],
                'delta':mine['val_roc_auc']-r['Val_AUC'],
                'recorded_val_recall':r['Val_Recall'],'recomputed_val_recall':mine['val_recall']})
cdf=pd.DataFrame(cmp); print(cdf.to_string(index=False))
cdf.to_csv(TAB/'recorded_vs_recomputed_validation.csv', index=False)

print('\n--- comparison with recorded test_metrics.csv (best model = lightgbm) ---')
tm = pd.read_csv('reports/results/test_metrics.csv').iloc[0]
mine = res[res.model=='lightgbm'].iloc[0]
tcmp = pd.DataFrame([
 {'metric':'AUC ROC','recorded':tm['AUC ROC'],'recomputed':mine['test_roc_auc']},
 {'metric':'Average Precision','recorded':tm['Average Precision'],'recomputed':mine['test_pr_auc']},
 {'metric':'Accuracy','recorded':tm['Accuracy'],'recomputed':mine['test_accuracy']},
 {'metric':'Precision','recorded':tm['Precision'],'recomputed':mine['test_precision']},
 {'metric':'Recall','recorded':tm['Recall'],'recomputed':mine['test_recall']},
 {'metric':'F1 Score','recorded':tm['F1 Score'],'recomputed':mine['test_f1']}])
tcmp['delta']=tcmp.recomputed-tcmp.recorded
print(tcmp.to_string(index=False))
tcmp.to_csv(TAB/'recorded_vs_recomputed_test.csv', index=False)

print('\n--- LightGBM feature-name check ---')
lgbm = models['lightgbm']
print('model feature_name_[:6]:', lgbm.feature_name_[:6])
print('X_test.columns[:6]     :', X_test.columns[:6].tolist())
diff=[(a,b) for a,b in zip(lgbm.feature_name_, X_test.columns) if a!=b]
print('n mismatching feature names:', len(diff))
print('examples:', diff[:6])
