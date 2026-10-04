"""Audit 4: threshold sweep, calibration, risk banding, cost curves, bootstrap CIs (test set)."""
import numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.metrics import (roc_auc_score, average_precision_score, confusion_matrix,
                             precision_score, recall_score, f1_score, brier_score_loss)
from sklearn.calibration import calibration_curve
OUT=Path('reports/evidence'); TAB=Path('reports/tables')
d = np.load(OUT/'predicted_probabilities.npz')
y_test = d['y_test']; p = d['lightgbm_test']
print('n test', len(y_test), 'positives', int(y_test.sum()), 'base rate %.4f'%y_test.mean())
print('proba stats: min %.4f p05 %.4f median %.4f mean %.4f p95 %.4f max %.4f' %
      (p.min(), np.percentile(p,5), np.median(p), p.mean(), np.percentile(p,95), p.max()))
print('mean predicted prob %.4f vs observed base rate %.4f  -> calibration bias %.4f'
      % (p.mean(), y_test.mean(), p.mean()-y_test.mean()))
print('Brier %.4f' % brier_score_loss(y_test,p))

# threshold sweep
rows=[]
for thr in np.arange(0.05,0.96,0.05):
    yh=(p>=thr).astype(int)
    tn,fp,fn,tp = confusion_matrix(y_test,yh).ravel()
    rows.append(dict(threshold=round(thr,2), approved=int((yh==0).sum()), rejected=int((yh==1).sum()),
        approval_rate=(yh==0).mean(), TN=tn,FP=fp,FN=fn,TP=tp,
        precision=precision_score(y_test,yh,zero_division=0), recall=recall_score(y_test,yh,zero_division=0),
        f1=f1_score(y_test,yh,zero_division=0), specificity=tn/(tn+fp),
        bad_rate_in_approved=fn/max(tn+fn,1)))
t=pd.DataFrame(rows); t.to_csv(TAB/'threshold_sweep_lightgbm_test.csv', index=False)
print('\nThreshold sweep (test, LightGBM):')
print(t[['threshold','approval_rate','precision','recall','f1','specificity','bad_rate_in_approved']].round(4).to_string(index=False))

# cost curve using project's own default costs (evaluation.BusinessMetrics defaults fp=1000, fn=5000)
for fpc,fnc in [(1000,5000),(1000,10000),(500,5000)]:
    c = t.FP*fpc + t.FN*fnc
    best = t.threshold[c.idxmin()]
    print(f'cost fp={fpc} fn={fnc}: optimal threshold={best:.2f}  min cost={c.min():,.0f} EUR '
          f'(cost at 0.50 = {c[t.threshold.round(2)==0.50].values[0]:,.0f})')

# calibration
frac_pos, mean_pred = calibration_curve(y_test, p, n_bins=10, strategy='quantile')
cal=pd.DataFrame({'mean_predicted':mean_pred,'observed_frac_positive':frac_pos})
cal.to_csv(TAB/'calibration_lightgbm_test.csv', index=False)
print('\nCalibration (10 quantile bins):'); print(cal.round(4).to_string(index=False))

# risk bands (deciles) - gains / lift table
df=pd.DataFrame({'p':p,'y':y_test})
df['decile']=pd.qcut(df.p, 10, labels=False, duplicates='drop')
g=df.groupby('decile').agg(n=('y','size'), bads=('y','sum'), mean_p=('p','mean'),
                           min_p=('p','min'), max_p=('p','max'))
g['bad_rate']=g.bads/g.n
g=g.sort_index(ascending=False)
g['cum_bads']=g.bads.cumsum(); g['cum_n']=g.n.cumsum()
g['cum_pct_bads']=g.cum_bads/df.y.sum(); g['cum_pct_pop']=g.cum_n/len(df)
g['lift']=g.bad_rate/df.y.mean()
g.to_csv(TAB/'risk_deciles_lightgbm_test.csv')
print('\nRisk deciles (10 = riskiest):'); print(g.round(4).to_string())

# KS statistic + Gini
from scipy.stats import ks_2samp
ks = ks_2samp(p[y_test==1], p[y_test==0]).statistic
auc = roc_auc_score(y_test,p)
print(f'\nKS statistic = {ks:.4f}   AUC = {auc:.4f}   Gini = {2*auc-1:.4f}')

# bootstrap CI for all models on TEST
rng=np.random.default_rng(42); n=len(y_test)
boot={}
for name in ['lightgbm','xgboost','catboost','logistic_regression','random_forest','decision_tree']:
    pp=d[f'{name}_test']; aucs=[]
    for _ in range(1000):
        idx=rng.integers(0,n,n)
        if y_test[idx].sum() in (0,len(idx)): continue
        aucs.append(roc_auc_score(y_test[idx],pp[idx]))
    boot[name]=dict(auc=float(roc_auc_score(y_test,pp)), mean=float(np.mean(aucs)),
                    lo=float(np.percentile(aucs,2.5)), hi=float(np.percentile(aucs,97.5)))
    print(f"{name:22s} test AUC {boot[name]['auc']:.4f}  95% CI [{boot[name]['lo']:.4f}, {boot[name]['hi']:.4f}]")
pd.DataFrame(boot).T.to_csv(TAB/'test_auc_bootstrap_ci.csv')
json.dump({'ks':float(ks),'gini':float(2*auc-1),'brier':float(brier_score_loss(y_test,p)),
           'mean_pred':float(p.mean()),'base_rate':float(y_test.mean()),'bootstrap':boot},
          open(OUT/'threshold_calibration.json','w'), indent=2)
