"""Audit 13 - independently re-run the SHAP analysis of notebook 04 and extend it.
Nothing in reports/figures or reports/results is overwritten; new output goes to
reports/figures_new/ and reports/tables/."""
import json, warnings
import numpy as np, pandas as pd, joblib, shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
warnings.filterwarnings('ignore')

P = Path('data/processed'); FIG = Path('reports/figures_new'); TAB = Path('reports/tables')
RS = 42
m = joblib.load('models/best_model.joblib')
X = pd.read_csv(P / 'X_test_scaled.csv')
y = pd.read_csv(P / 'y_test.csv')['TARGET']

# --- reproduce notebook 04 exactly: np.random.seed(42), choice of 500 rows
np.random.seed(RS)
idx = np.random.choice(len(X), size=500, replace=False)
Xs = X.iloc[idx].copy(); ys = y.iloc[idx].copy()
expl = shap.TreeExplainer(m)
sv = expl.shap_values(Xs)
if isinstance(sv, list):
    sv = sv[1]
base = expl.expected_value
base = base[1] if isinstance(base, (list, np.ndarray)) and np.size(base) > 1 else float(np.ravel(base)[0])
print(f'SHAP values {sv.shape}; expected_value (log-odds) = {base:.4f} '
      f'-> p = {1/(1+np.exp(-base)):.4f}')

mine = pd.DataFrame({'feature': Xs.columns, 'shap_recomputed': np.abs(sv).mean(0)})
orig = pd.read_csv('reports/results/shap_feature_importance.csv')
cmp = orig.merge(mine, on='feature')
cmp['abs_delta'] = (cmp.shap_importance - cmp.shap_recomputed).abs()
cmp.sort_values('shap_importance', ascending=False).to_csv(TAB / 'shap_reproduction_check.csv', index=False)
print(f'max |delta| vs the stored shap_feature_importance.csv: {cmp.abs_delta.max():.3e}')
print(f'Spearman rank correlation of the two rankings: '
      f'{cmp.shap_importance.rank().corr(cmp.shap_recomputed.rank(), method="spearman"):.6f}')
print('\nTop 10 reproduced:')
print(cmp.sort_values("shap_recomputed", ascending=False).head(10)[
      ["feature", "shap_importance", "shap_recomputed"]].round(5).to_string(index=False))

# --- additivity check: base + sum(shap) == model log-odds
raw = m.predict_proba(Xs)[:, 1]
logodds = np.log(raw / (1 - raw))
recon = base + sv.sum(1)
print(f'\nAdditivity check: max |base + Σφ − model log-odds| = {np.abs(recon - logodds).max():.2e}')

# --- NEW analysis, not in the original project: beeswarm + directionality table
fig = plt.figure(figsize=(7.6, 5.4))
shap.summary_plot(sv, Xs, max_display=18, show=False, plot_size=None)
plt.title('SHAP beeswarm — LightGBM, 500 test applicants', fontsize=10, fontweight='bold')
plt.xlabel('SHAP value (impact on the log-odds of default)', fontsize=8)
plt.tight_layout()
plt.savefig(FIG / 'F17_shap_beeswarm.png', dpi=170, bbox_inches='tight', facecolor='white')
plt.close()
print('\nwrote F17_shap_beeswarm.png')

# directionality: sign of corr(feature value, its own SHAP value)
rows = []
for i, f in enumerate(Xs.columns):
    if Xs[f].nunique() < 2:
        continue
    r = np.corrcoef(Xs[f].values, sv[:, i])[0, 1]
    rows.append({'feature': f, 'mean_abs_shap': np.abs(sv[:, i]).mean(),
                 'corr_value_vs_shap': r,
                 'direction': 'higher value → HIGHER risk' if r > 0.05 else
                              'higher value → LOWER risk' if r < -0.05 else 'non-monotone / weak'})
dirn = pd.DataFrame(rows).sort_values('mean_abs_shap', ascending=False)
dirn.to_csv(TAB / 'shap_directionality.csv', index=False)
print('\nDirection of effect for the 15 strongest features (new analysis):')
print(dirn.head(15).round(4).to_string(index=False))

# --- adverse-action style reason codes for three example applicants (new analysis)
prob = m.predict_proba(Xs)[:, 1]
picks = {'highest risk': int(prob.argmax()), 'median risk': int(np.argsort(prob)[len(prob) // 2]),
         'lowest risk': int(prob.argmin())}
lines = []
for label, i in picks.items():
    contrib = pd.Series(sv[i], index=Xs.columns).sort_values(ascending=False)
    lines.append({'applicant': label, 'predicted_score': round(float(prob[i]), 4),
                  'actual_outcome': 'default' if ys.iloc[i] == 1 else 'repaid',
                  'top_3_reasons_increasing_risk': ' | '.join(
                      f'{k} ({v:+.3f})' for k, v in contrib.head(3).items()),
                  'top_3_reasons_decreasing_risk': ' | '.join(
                      f'{k} ({v:+.3f})' for k, v in contrib.tail(3).items())})
rc = pd.DataFrame(lines)
rc.to_csv(TAB / 'shap_reason_codes_examples.csv', index=False)
print('\nReason-code style explanations (new analysis):')
for _, r in rc.iterrows():
    print(f"\n{r.applicant}: score {r.predicted_score}, actual = {r.actual_outcome}")
    print(f"  raises risk : {r.top_3_reasons_increasing_risk}")
    print(f"  lowers risk : {r.top_3_reasons_decreasing_risk}")

json.dump({'expected_value_logodds': float(base),
           'expected_value_prob': float(1 / (1 + np.exp(-base))),
           'max_delta_vs_stored': float(cmp.abs_delta.max()),
           'additivity_max_error': float(np.abs(recon - logodds).max())},
          open('reports/evidence/shap_recheck.json', 'w'), indent=2)
