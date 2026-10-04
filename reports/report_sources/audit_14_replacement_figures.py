"""Audit 14 - correct replacements for the two EDA figures that were rendered from the
notebook's synthetic fallback frame (08_correlation_analysis.png and
09_days_employed_anomaly.png), plus two further EDA figures for the report."""
import warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
warnings.filterwarnings('ignore')

FIG = Path('reports/figures_new')
df = pd.read_csv('data/raw/home-credit-default-risk/application_train.csv')
plt.rcParams.update({'figure.dpi': 160, 'savefig.dpi': 160, 'font.size': 9,
                     'axes.titlesize': 9, 'axes.titleweight': 'bold', 'axes.labelsize': 9,
                     'axes.grid': True, 'grid.alpha': .25, 'axes.spines.top': False,
                     'axes.spines.right': False})
C = {'good': '#2E7D5B', 'bad': '#B3382C', 'blue': '#2E86AB', 'grey': '#6b7280', 'amber': '#C77700'}


def save(fig, n):
    fig.savefig(FIG / n, bbox_inches='tight', facecolor='white'); plt.close(fig); print('  wrote', n)


# ---- F18: the DAYS_EMPLOYED anomaly, plotted correctly
AN = 365243
fig, ax = plt.subplots(1, 3, figsize=(8.8, 2.9))
ax[0].hist(df.DAYS_EMPLOYED, bins=60, color=C['bad'], edgecolor='white')
ax[0].set_title('As stored: the sentinel dominates the axis')
ax[0].set_xlabel('DAYS_EMPLOYED'); ax[0].set_ylabel('applicants')
ax[0].annotate(f'365243\n{(df.DAYS_EMPLOYED==AN).sum():,} rows\n(18.0%)', xy=(AN, 55000),
               xytext=(150000, 150000), fontsize=7, color=C['bad'],
               arrowprops=dict(arrowstyle='->', color=C['bad'], lw=1))
ax[1].hist(df.loc[df.DAYS_EMPLOYED != AN, 'DAYS_EMPLOYED'], bins=60, color=C['blue'], edgecolor='white')
ax[1].set_title('Sentinel removed: the true distribution')
ax[1].set_xlabel('DAYS_EMPLOYED (negative = days ago)')
grp = pd.Series(np.where(df.DAYS_EMPLOYED == AN, 'sentinel\n(not employed)', 'employed'))
d = df.groupby(grp.values)['TARGET'].agg(['mean', 'size'])
b = ax[2].bar(d.index, d['mean'] * 100, color=[C['blue'], C['amber']], width=.5)
ax[2].axhline(df.TARGET.mean() * 100, ls='--', lw=1, color=C['grey'],
              label=f'portfolio {df.TARGET.mean()*100:.2f}%')
for r, (m, n) in zip(b, d.values):
    ax[2].text(r.get_x() + r.get_width() / 2, m * 100 + .15, f'{m*100:.2f}%\nn={n:,}', ha='center', fontsize=7)
ax[2].set_ylim(0, 11); ax[2].set_ylabel('default rate (%)'); ax[2].legend(fontsize=7)
ax[2].set_title('The sentinel is protective, not noise')
fig.subplots_adjust(wspace=.32)
save(fig, 'F18_days_employed_corrected.png')

# ---- F19: the collinearity the EDA notebook missed
num = df.select_dtypes(include=[np.number]).drop(columns=['SK_ID_CURR'])
eda_slice = ['TARGET'] + [c for c in num.columns if c != 'TARGET'][:20]
cm_slice = df[eda_slice].corr()
cm_all = num.corr().abs()
np.fill_diagonal(cm_all.values, 0)
pairs = cm_all.where(np.triu(np.ones(cm_all.shape), 1).astype(bool)).stack().sort_values(ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={'width_ratios':[1,1.12]})
im = ax[0].imshow(cm_slice.values, cmap='RdBu_r', vmin=-1, vmax=1)
ax[0].set_xticks(range(len(eda_slice))); ax[0].set_xticklabels(eda_slice, rotation=90, fontsize=5.2)
ax[0].set_yticks(range(len(eda_slice))); ax[0].set_yticklabels(eda_slice, fontsize=5.2)
ax[0].grid(False)
ax[0].set_title('The slice the EDA cell actually examined\n(21 of 106 numeric columns)', fontsize=8.5)
for (i, j) in [(eda_slice.index('AMT_CREDIT'), eda_slice.index('AMT_GOODS_PRICE')),
               (eda_slice.index('DAYS_EMPLOYED'), eda_slice.index('FLAG_EMP_PHONE')),
               (eda_slice.index('REGION_RATING_CLIENT'), eda_slice.index('REGION_RATING_CLIENT_W_CITY')),
               (eda_slice.index('CNT_CHILDREN'), eda_slice.index('CNT_FAM_MEMBERS'))]:
    ax[0].add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec='#111', lw=1.4))
    ax[0].add_patch(plt.Rectangle((i - .5, j - .5), 1, 1, fill=False, ec='#111', lw=1.4))
cb = plt.colorbar(im, ax=ax[0], orientation='horizontal', fraction=.045, pad=.30)
cb.ax.tick_params(labelsize=6)
top = pairs.head(14)[::-1]
ax[1].barh(range(len(top)), top.values, color=C['bad'])
ax[1].set_yticks(range(len(top)))
ax[1].set_yticklabels([f'{a[:26]} ~ {b[:26]}' for a, b in top.index], fontsize=5.6)
ax[1].set_xlim(.9, 1.005); ax[1].set_xlabel('|Pearson r|')
ax[1].set_title(f'{int((pairs>.8).sum())} pairs across the full frame exceed |r| = 0.8\n'
                '(the notebook reported none)', fontsize=8.5)
fig.subplots_adjust(wspace=.80)
save(fig, 'F19_collinearity_corrected.png')

# ---- F20: default rate by every categorical variable, sorted
cats = ['NAME_CONTRACT_TYPE', 'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'NAME_TYPE_SUITE',
        'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE',
        'OCCUPATION_TYPE']
rows = []
for c in cats:
    g = df.groupby(c)['TARGET'].agg(['mean', 'size'])
    g = g[g['size'] >= 200]
    for k, r in g.iterrows():
        rows.append({'var': c, 'level': str(k)[:28], 'rate': r['mean'] * 100, 'n': int(r['size'])})
t = pd.DataFrame(rows).sort_values('rate')
t.to_csv('reports/tables/default_rate_by_category_level.csv', index=False)
fig, ax = plt.subplots(figsize=(7.2, 8.4))
base = df.TARGET.mean() * 100
ax.barh(range(len(t)), t.rate, color=[C['bad'] if v > base else C['blue'] for v in t.rate])
ax.set_yticks(range(len(t)))
ax.set_yticklabels([f'{r["var"][:22]} = {r["level"]}' for _, r in t.iterrows()], fontsize=5.6)
ax.axvline(base, ls='--', lw=1, color=C['grey'])
ax.text(base + .1, len(t) - 1, f'portfolio average {base:.2f}%', fontsize=6.5, color=C['grey'])
for i, (v, n) in enumerate(zip(t.rate, t.n)):
    ax.text(v + .1, i, f'{v:.1f}%  (n={n:,})', va='center', fontsize=5.2)
ax.set_xlabel('observed default rate (%)'); ax.set_xlim(0, t.rate.max() * 1.35)
ax.set_title('Observed default rate for every categorical level with at least 200 applicants',
             fontsize=9.5)
save(fig, 'F20_default_rate_all_categories.png')

# ---- F21: EXT_SOURCE_1 imputation distortion
med = df.EXT_SOURCE_1.median()
fig, ax = plt.subplots(1, 2, figsize=(8.6, 2.9))
ax[0].hist(df.EXT_SOURCE_1.dropna(), bins=60, color=C['blue'], edgecolor='white', label='observed (43.6%)')
ax[0].set_title(f'EXT_SOURCE_1 as observed — {df.EXT_SOURCE_1.isnull().mean()*100:.1f}% of rows are empty')
ax[0].set_xlabel('score'); ax[0].set_ylabel('applicants'); ax[0].legend(fontsize=7)
filled = df.EXT_SOURCE_1.fillna(med)
ax[1].hist(filled, bins=60, color=C['amber'], edgecolor='white')
ax[1].axvline(med, color=C['bad'], lw=1.4, label=f'median {med:.3f} — {df.EXT_SOURCE_1.isnull().sum():,} rows')
ax[1].set_title('After the project\'s median imputation')
ax[1].set_xlabel('score'); ax[1].legend(fontsize=7)
fig.subplots_adjust(wspace=.24)
save(fig, 'F21_ext_source_1_imputation.png')
print('\ndone')
