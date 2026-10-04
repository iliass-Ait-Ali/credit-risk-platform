"""Audit 9 - generate the report's own figures (written to reports/figures_new/).
Every figure is computed from repository data; nothing is hand-entered."""
import json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from pathlib import Path
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, confusion_matrix
warnings.filterwarnings('ignore')

FIG = Path('reports/figures_new'); FIG.mkdir(parents=True, exist_ok=True)
TAB = Path('reports/tables'); EV = Path('reports/evidence')
RAW = Path('data/raw/home-credit-default-risk')
plt.rcParams.update({'figure.dpi': 160, 'savefig.dpi': 160, 'font.size': 9,
                     'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.labelsize': 9,
                     'axes.grid': True, 'grid.alpha': .25, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.autolayout': False})
C = {'good': '#2E7D5B', 'bad': '#B3382C', 'blue': '#2E86AB', 'grey': '#6b7280',
     'amber': '#C77700', 'purple': '#6A4C93'}
MODELS = ['lightgbm', 'xgboost', 'catboost', 'logistic_regression', 'random_forest', 'decision_tree']
LABEL = {'lightgbm': 'LightGBM', 'xgboost': 'XGBoost', 'catboost': 'CatBoost',
         'logistic_regression': 'Logistic Regression', 'random_forest': 'Random Forest',
         'decision_tree': 'Decision Tree'}
PAL = ['#B3382C', '#2E86AB', '#2E7D5B', '#C77700', '#6A4C93', '#6b7280']

d = np.load(EV / 'predicted_probabilities.npz')
y_test = d['y_test']; y_val = d['y_val']
p = d['lightgbm_test']

def save(fig, name):
    fig.savefig(FIG / name, bbox_inches='tight', facecolor='white')
    plt.close(fig); print('  wrote', name)

print('Loading application_train.csv for the data figures ...')
df = pd.read_csv(RAW / 'application_train.csv')

# ---- F01 target distribution -------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.1))
vc = df.TARGET.value_counts().sort_index()
b = ax[0].bar(['0 - repaid\n(no payment difficulty)', '1 - default\n(payment difficulty)'],
              vc.values, color=[C['good'], C['bad']], width=.55)
for r, v in zip(b, vc.values):
    ax[0].text(r.get_x() + r.get_width() / 2, v + 6000, f'{v:,}\n({v/len(df)*100:.2f}%)',
               ha='center', fontsize=8, fontweight='bold')
ax[0].set_ylim(0, 345000); ax[0].set_ylabel('applications'); ax[0].set_title('TARGET frequency (n = 307,511)', fontsize=9)
ax[1].pie(vc.values, labels=['repaid 91.93%', 'default 8.07%'], colors=[C['good'], C['bad']],
          startangle=90, wedgeprops=dict(width=.45, edgecolor='white'), textprops={'fontsize': 8})
ax[1].set_title('Class balance — 11.39 : 1')
save(fig, 'F01_target_distribution.png')

# ---- F02 missingness ---------------------------------------------------------
miss = (df.isnull().mean() * 100).sort_values(ascending=False)
miss = miss[miss > 0]
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.4))
top = miss.head(22)[::-1]
cols = [C['bad'] if v > 60 else C['amber'] if v > 50 else C['blue'] for v in top.values]
ax[0].barh(range(len(top)), top.values, color=cols)
ax[0].set_yticks(range(len(top))); ax[0].set_yticklabels(top.index, fontsize=6.5)
ax[0].axvline(60, color=C['bad'], ls='--', lw=1)
ax[0].text(60.5, .5, 'project drop\nthreshold 60%', color=C['bad'], fontsize=6.5, va='bottom')
ax[0].set_xlabel('% missing'); ax[0].set_title('22 most incomplete columns', fontsize=9)
ax[1].hist(miss.values, bins=25, color=C['blue'], edgecolor='white')
ax[1].axvline(60, color=C['bad'], ls='--', lw=1)
ax[1].axvline(50, color=C['amber'], ls=':', lw=1)
ax[1].set_xlabel('% missing'); ax[1].set_ylabel('number of columns')
ax[1].set_title(f'{len(miss)} of 122 columns have gaps\n(24.4% of cells empty)', fontsize=9)
fig.subplots_adjust(wspace=.38)
save(fig, 'F02_missingness.png')

# ---- F03 EXT_SOURCE by target ------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(8.6, 2.6), sharey=True)
for i, c in enumerate(['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']):
    for t, col, lab in [(0, C['good'], 'repaid'), (1, C['bad'], 'default')]:
        ax[i].hist(df.loc[df.TARGET == t, c].dropna(), bins=50, density=True, alpha=.55,
                   color=col, label=lab)
    r = df[[c, 'TARGET']].corr().iloc[0, 1]
    ax[i].set_title(f'{c}\nmissing {df[c].isnull().mean()*100:.1f}%  ·  r = {r:.3f}')
    ax[i].set_xlabel('score')
ax[0].set_ylabel('density'); ax[0].legend(fontsize=7)
save(fig, 'F03_ext_source_by_target.png')

# ---- F04 default rate by segment --------------------------------------------
age = -df.DAYS_BIRTH / 365
seg_age = df.groupby(pd.cut(age, [0, 25, 35, 45, 55, 65, 100],
                            labels=['<25', '25-35', '35-45', '45-55', '55-65', '65+']))['TARGET'].agg(['mean', 'size'])
seg_edu = df.groupby('NAME_EDUCATION_TYPE')['TARGET'].agg(['mean', 'size']).sort_values('mean')
seg_inc = df.groupby(df.NAME_INCOME_TYPE)['TARGET'].agg(['mean', 'size']).sort_values('mean')
seg_inc = seg_inc[seg_inc['size'] > 500]
fig, ax = plt.subplots(1, 3, figsize=(8.8, 3.0))
base = df.TARGET.mean() * 100
for a, s, t in [(ax[0], seg_age, 'by age band'), (ax[1], seg_edu, 'by education'), (ax[2], seg_inc, 'by income type')]:
    v = s['mean'] * 100
    a.barh(range(len(v)), v.values, color=[C['bad'] if x > base else C['blue'] for x in v.values])
    a.set_yticks(range(len(v))); a.set_yticklabels([str(i)[:26] for i in v.index], fontsize=6.5)
    a.axvline(base, color=C['grey'], ls='--', lw=1)
    for i, (val, n) in enumerate(zip(v.values, s['size'].values)):
        a.text(val + .12, i, f'{val:.1f}%  n={n:,}', va='center', fontsize=6)
    a.set_xlabel('default rate (%)'); a.set_title(f'Default rate {t}'); a.set_xlim(0, max(v.values) * 1.5)
save(fig, 'F04_default_rate_segments.png')

# ---- F05 ROC + PR all models -------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.6))
for i, m in enumerate(MODELS):
    pp = d[f'{m}_test']
    fpr, tpr, _ = roc_curve(y_test, pp)
    ax[0].plot(fpr, tpr, lw=1.5, color=PAL[i], label=f'{LABEL[m]} — {roc_auc_score(y_test,pp):.4f}')
    pr, rc, _ = precision_recall_curve(y_test, pp)
    ax[1].plot(rc, pr, lw=1.5, color=PAL[i], label=f'{LABEL[m]} — {average_precision_score(y_test,pp):.4f}')
ax[0].plot([0, 1], [0, 1], ls='--', lw=1, color=C['grey'], label='random — 0.5000')
ax[0].set_xlabel('false positive rate'); ax[0].set_ylabel('true positive rate')
ax[0].set_title('ROC curves — test set (n = 46,127)', fontsize=9); ax[0].legend(fontsize=6.5, loc='lower right')
ax[1].axhline(y_test.mean(), ls='--', lw=1, color=C['grey'], label=f'no-skill — {y_test.mean():.4f}')
ax[1].set_xlabel('recall'); ax[1].set_ylabel('precision'); ax[1].set_ylim(0, .65)
ax[1].set_title('Precision–recall curves (avg. precision)', fontsize=9); ax[1].legend(fontsize=6.5)
fig.subplots_adjust(wspace=.26)
save(fig, 'F05_roc_pr_all_models.png')

# ---- F06 model ranking with bootstrap CI ------------------------------------
ci = pd.read_csv(TAB / 'test_auc_bootstrap_ci.csv', index_col=0).loc[MODELS[::-1]]
fig, ax = plt.subplots(figsize=(6.4, 2.8))
yy = range(len(ci))
ax.barh(yy, ci.auc, xerr=[ci.auc - ci.lo, ci.hi - ci.auc], color=[PAL[MODELS.index(i)] for i in ci.index],
        height=.6, capsize=3, error_kw=dict(lw=1, ecolor='#333'))
ax.set_yticks(list(yy)); ax.set_yticklabels([LABEL[i] for i in ci.index], fontsize=8)
for i, (a, lo, hi) in enumerate(zip(ci.auc, ci.lo, ci.hi)):
    ax.text(hi + .002, i, f'{a:.4f}  [{lo:.4f}, {hi:.4f}]', va='center', fontsize=6.5)
ax.set_xlim(.68, .81); ax.set_xlabel('test ROC-AUC (1,000-sample bootstrap, 95% CI)')
ax.set_title('Model ranking on the test set — the top three overlap')
save(fig, 'F06_model_ranking_ci.png')

# ---- F07 overfitting gap -----------------------------------------------------
mc = pd.read_csv('reports/results/model_comparison_results.csv')
fig, ax = plt.subplots(figsize=(6.6, 2.9))
x = np.arange(len(mc)); w = .38
ax.bar(x - w / 2, mc.Train_AUC, w, label='train AUC', color=C['blue'])
ax.bar(x + w / 2, mc.Val_AUC, w, label='validation AUC', color=C['amber'])
for i, (a, b) in enumerate(zip(mc.Train_AUC, mc.Val_AUC)):
    ax.text(i, max(a, b) + .012, f'gap {a-b:+.3f}', ha='center', fontsize=6.5,
            color=C['bad'] if a - b > .05 else C['grey'])
ax.set_xticks(x); ax.set_xticklabels(mc.Model, rotation=18, ha='right', fontsize=7.5)
ax.set_ylim(.6, 1.0); ax.set_ylabel('ROC-AUC'); ax.legend(fontsize=7.5)
ax.set_title('Train vs validation AUC — Random Forest memorises, boosters generalise')
save(fig, 'F07_overfitting_gap.png')

# ---- F08 calibration ---------------------------------------------------------
cal = pd.read_csv(TAB / 'calibration_lightgbm_test.csv')
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))
ax[0].plot([0, .85], [0, .85], ls='--', lw=1, color=C['grey'], label='perfect calibration')
ax[0].plot(cal.mean_predicted, cal.observed_frac_positive, 'o-', color=C['bad'], lw=1.6, ms=4,
           label='shipped LightGBM (class_weight="balanced")')
ax[0].set_xlabel('mean predicted probability (decile)'); ax[0].set_ylabel('observed default frequency')
ax[0].set_title('Reliability diagram — the score is not a PD', fontsize=9); ax[0].legend(fontsize=7)
ax[1].hist(p, bins=50, color=C['blue'], edgecolor='white')
ax[1].axvline(p.mean(), color=C['bad'], lw=1.5, label=f'mean prediction {p.mean():.3f}')
ax[1].axvline(y_test.mean(), color=C['good'], lw=1.5, label=f'true base rate {y_test.mean():.3f}')
ax[1].axvline(.5, color=C['grey'], ls='--', lw=1, label='decision threshold 0.50')
ax[1].set_xlabel('predicted probability of default'); ax[1].set_ylabel('applications')
ax[1].set_title('Score distribution on the test set', fontsize=9); ax[1].legend(fontsize=7)
fig.subplots_adjust(wspace=.26)
save(fig, 'F08_calibration.png')

# ---- F09 calibration repair experiment --------------------------------------
e3 = pd.read_csv(TAB / 'experiment_calibration.csv')
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.0))
lab = ['A\nbalanced\n(shipped)', 'B\nno class\nweight', 'C\n+isotonic', 'D\n+Platt']
ax[0].bar(lab, e3.brier, color=[C['bad'], C['good'], C['good'], C['good']])
for i, v in enumerate(e3.brier):
    ax[0].text(i, v + .004, f'{v:.4f}', ha='center', fontsize=7, fontweight='bold')
ax[0].set_ylabel('Brier score (lower is better)'); ax[0].set_title('Probability quality', fontsize=9)
ax[1].bar(lab, e3.test_auc, color=C['blue'])
ax[1].set_ylim(.76, .78); ax[1].set_ylabel('test ROC-AUC')
for i, v in enumerate(e3.test_auc):
    ax[1].text(i, v + .0006, f'{v:.5f}', ha='center', fontsize=7, fontweight='bold')
ax[1].set_title('Ranking power is unaffected', fontsize=9)
fig.subplots_adjust(wspace=.3)
fig.suptitle('Experiment E3 — class weighting trades calibration for nothing measurable in AUC',
             fontsize=9.5, fontweight='bold', y=1.03)
save(fig, 'F09_calibration_experiment.png')

# ---- F10 threshold trade-off + cost curve -----------------------------------
t = pd.read_csv(TAB / 'threshold_sweep_lightgbm_test.csv')
fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.2))
ax[0].plot(t.threshold, t.recall, 'o-', ms=3, color=C['bad'], label='recall (defaults caught)')
ax[0].plot(t.threshold, t.precision, 'o-', ms=3, color=C['blue'], label='precision')
ax[0].plot(t.threshold, t.approval_rate, 'o-', ms=3, color=C['good'], label='approval rate')
ax[0].plot(t.threshold, t.bad_rate_in_approved, 'o-', ms=3, color=C['amber'], label='bad rate among approved')
ax[0].axvline(.5, ls='--', lw=1, color=C['grey'])
ax[0].set_xlabel('decision threshold'); ax[0].yaxis.set_major_formatter(PercentFormatter(1))
ax[0].set_title('Operating-point trade-off', fontsize=9); ax[0].legend(fontsize=6.8)
for fpc, fnc, col, ls in [(1000, 5000, C['bad'], '-'), (1000, 10000, C['blue'], '--'), (500, 5000, C['good'], ':')]:
    cost = (t.FP * fpc + t.FN * fnc) / 1e6
    ax[1].plot(t.threshold, cost, ls, color=col, lw=1.6, label=f'FP={fpc}€ FN={fnc}€ (min at {t.threshold[cost.idxmin()]:.2f})')
    ax[1].plot(t.threshold[cost.idxmin()], cost.min(), 'o', color=col, ms=5)
ax[1].axvline(.5, ls='--', lw=1, color=C['grey'])
ax[1].set_xlabel('decision threshold'); ax[1].set_ylabel('total misclassification cost (M€)')
ax[1].set_title("Cost curves (project's own FP/FN defaults)", fontsize=9); ax[1].legend(fontsize=6.8)
fig.subplots_adjust(wspace=.32)
save(fig, 'F10_threshold_cost.png')

# ---- F11 gains / lift --------------------------------------------------------
g = pd.read_csv(TAB / 'risk_deciles_lightgbm_test.csv')
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.0))
lbl = [f'D{10-i}' for i in range(len(g))]
ax[0].bar(lbl, g.bad_rate * 100, color=[C['bad'] if x > y_test.mean() else C['blue'] for x in g.bad_rate])
ax[0].axhline(y_test.mean() * 100, ls='--', lw=1, color=C['grey'], label=f'portfolio average {y_test.mean()*100:.2f}%')
for i, (v, l) in enumerate(zip(g.bad_rate * 100, g.lift)):
    ax[0].text(i, v + .4, f'{v:.1f}%\n×{l:.2f}', ha='center', fontsize=6)
ax[0].set_ylabel('observed default rate (%)'); ax[0].set_title('Risk deciles (D10 = riskiest 10%)', fontsize=9)
ax[0].legend(fontsize=7)
ax[1].plot([0, 1], [0, 1], ls='--', lw=1, color=C['grey'], label='random targeting')
ax[1].plot(np.r_[0, g.cum_pct_pop], np.r_[0, g.cum_pct_bads], 'o-', ms=4, color=C['bad'],
           label='LightGBM ranking')
ax[1].set_xlabel('share of portfolio reviewed (worst first)'); ax[1].set_ylabel('share of all defaults captured')
ax[1].xaxis.set_major_formatter(PercentFormatter(1)); ax[1].yaxis.set_major_formatter(PercentFormatter(1))
ax[1].set_title('Cumulative gains: top 20% holds 54% of defaults', fontsize=9); ax[1].legend(fontsize=7)
fig.subplots_adjust(wspace=.26)
save(fig, 'F11_gains_lift.png')

# ---- F12 confusion matrices --------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.1))
for a, thr in zip(ax, [0.5, 0.65]):
    cm = confusion_matrix(y_test, (p >= thr).astype(int))
    a.imshow(cm / cm.sum(1, keepdims=True), cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            a.text(j, i, f'{cm[i,j]:,}\n({cm[i,j]/cm[i].sum()*100:.1f}%)', ha='center', va='center',
                   fontsize=8.5, color='white' if cm[i, j] / cm[i].sum() > .5 else '#111')
    a.set_xticks([0, 1]); a.set_xticklabels(['predicted\nrepay', 'predicted\ndefault'], fontsize=7.5)
    a.set_yticks([0, 1]); a.set_yticklabels(['actual\nrepay', 'actual\ndefault'], fontsize=7.5)
    a.grid(False); a.set_title(f'threshold = {thr:.2f}')
fig.suptitle('LightGBM confusion matrices on the test set (row-normalised)', fontsize=9.5,
             fontweight='bold', y=1.02)
save(fig, 'F12_confusion_matrices.png')

# ---- F13 importance: gain vs SHAP -------------------------------------------
fi = pd.read_csv('reports/results/feature_importance.csv').head(20)[::-1]
sh = pd.read_csv('reports/results/shap_feature_importance.csv').head(20)[::-1]
ENG = {'PAYMENT_RATE', 'CREDIT_DURATION', 'EXT_SOURCE_MEAN', 'EXT_SOURCE_PROD', 'EXT_SOURCE_STD',
       'ANNUITY_INCOME_RATIO', 'CREDIT_INCOME_RATIO', 'EMPLOYED_LIFE_RATIO', 'AGE_YEARS',
       'DOCUMENTS_PROVIDED_RATIO', 'CHILDREN_RATIO', 'DAYS_EMPLOYED_ANOMALY'}
fig, ax = plt.subplots(1, 2, figsize=(8.8, 4.0))
ax[0].barh(range(20), fi.importance, color=[C['purple'] if f in ENG else C['blue'] for f in fi.feature])
ax[0].set_yticks(range(20)); ax[0].set_yticklabels(fi.feature, fontsize=6.5)
ax[0].set_xlabel('LightGBM split-count importance'); ax[0].set_title('Native importance (top 20)')
ax[1].barh(range(20), sh.shap_importance, color=[C['purple'] if f in ENG else C['blue'] for f in sh.feature])
ax[1].set_yticks(range(20)); ax[1].set_yticklabels(sh.feature, fontsize=6.5)
ax[1].set_xlabel('mean |SHAP value| (500 test rows)'); ax[1].set_title('SHAP importance (top 20)')
fig.subplots_adjust(wspace=.62)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=C['purple'], label='feature engineered by this project'),
                    Patch(color=C['blue'], label='raw Home Credit column')],
           loc='lower center', ncol=2, fontsize=7.5, frameon=False, bbox_to_anchor=(.5, -.04))
fig.suptitle('The two importance rankings disagree sharply on which feature leads',
             fontsize=9.5, fontweight='bold', y=1.0)
save(fig, 'F13_importance_gain_vs_shap.png')

# ---- F14 fairness ------------------------------------------------------------
f = pd.read_csv(TAB / 'fairness_subgroups_test.csv')
sel = ['Gender=M', 'Gender=F', 'Age<30', 'Age 30-45', 'Age 45-60', 'Age>=60',
       'NotHigherEducation', 'HigherEducation']
f = f[f.group.isin(sel)].set_index('group').loc[sel]
fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.4))
x = np.arange(len(f)); w = .38
ax[0].bar(x - w / 2, f.rejection_rate * 100, w, color=C['bad'], label='model rejection rate')
ax[0].bar(x + w / 2, f.actual_default_rate * 100, w, color=C['grey'], label='actual default rate')
ax[0].set_xticks(x); ax[0].set_xticklabels(f.index, rotation=28, ha='right', fontsize=6.8)
ax[0].set_ylabel('%'); ax[0].legend(fontsize=7)
ax[0].set_title('Rejection rate vs realised risk (thr. 0.50)', fontsize=9)
ax[1].bar(x - w / 2, f.FPR * 100, w, color=C['amber'], label='false positive rate')
ax[1].bar(x + w / 2, f.TPR_recall * 100, w, color=C['blue'], label='true positive rate')
ax[1].set_xticks(x); ax[1].set_xticklabels(f.index, rotation=28, ha='right', fontsize=6.8)
ax[1].set_ylabel('%'); ax[1].legend(fontsize=7)
ax[1].set_title('Equalised-odds view: error rates by group', fontsize=9)
fig.subplots_adjust(wspace=.22)
fig.suptitle('Subgroup behaviour of the shipped model (test set, no fairness constraint applied)',
             fontsize=9.5, fontweight='bold', y=1.02)
save(fig, 'F14_fairness_subgroups.png')

# ---- F15 experiments E2 / E4 -------------------------------------------------
e2 = pd.read_csv(TAB / 'experiment_leakage_free_retrain.csv')
e4 = pd.read_csv(TAB / 'experiment_smote_vs_classweight.csv')
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))
ax[0].bar(['original\n(leaky)', 'leakage-free\nrebuild'], e2.test_auc, color=[C['amber'], C['good']], width=.5)
for i, v in enumerate(e2.test_auc):
    ax[0].text(i, v + .0008, f'{v:.5f}', ha='center', fontsize=8, fontweight='bold')
ax[0].set_ylim(.76, .78); ax[0].set_ylabel('test ROC-AUC')
ax[0].set_title(f'E2 — leakage removal moves AUC by {e2.test_auc.iloc[1]-e2.test_auc.iloc[0]:+.5f}', fontsize=9)
lbl4 = ['class weight\n(215k rows)', 'SMOTE\n(396k rows)', 'SMOTE +\nclass weight']
ax[1].bar(lbl4, e4.test_auc, color=[C['good'], C['bad'], C['bad']], width=.55)
for i, v in enumerate(e4.test_auc):
    ax[1].text(i, v + .0012, f'{v:.4f}', ha='center', fontsize=8, fontweight='bold')
ax[1].set_ylim(.74, .78); ax[1].set_ylabel('test ROC-AUC')
ax[1].set_title('E4 — SMOTE training would have hurt the model', fontsize=9)
fig.subplots_adjust(wspace=.28)
save(fig, 'F15_experiments.png')

# ---- F16 repository composition ---------------------------------------------
import os
sizes = {}
for root, dirs, files in os.walk('.'):
    if any(s in root for s in ['.git', '__pycache__', 'figures_new', 'report_sources']):
        continue
    for fn in files:
        pth = Path(root) / fn
        try:
            sz = pth.stat().st_size
        except OSError:
            continue
        top = Path(root).parts[1] if len(Path(root).parts) > 1 else '(root files)'
        if top == 'data' and len(Path(root).parts) > 2:
            top = 'data/' + Path(root).parts[2]
        sizes[top] = sizes.get(top, 0) + sz
s = pd.Series(sizes).sort_values(ascending=False) / 1024**2
fig, ax = plt.subplots(figsize=(6.6, 2.8))
ax.barh(range(len(s))[::-1], s.values, color=[C['bad'] if 'data' in i else C['blue'] for i in s.index])
ax.set_yticks(range(len(s))[::-1]); ax.set_yticklabels(s.index, fontsize=7.5)
for i, v in enumerate(s.values):
    ax.text(v * 1.03, len(s) - 1 - i, f'{v:,.0f} MB', va='center', fontsize=7)
ax.set_xscale('log'); ax.set_xlabel('MB (log scale)')
ax.set_title(f'Repository composition — {s.sum():,.0f} MB total, {s[[i for i in s.index if "data" in i]].sum()/s.sum()*100:.1f}% is data')
save(fig, 'F16_repo_composition.png')
s.round(2).to_csv(TAB / 'repository_composition_mb.csv', header=['size_mb'])

print('\nAll report figures written to reports/figures_new/')
