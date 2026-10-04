"""Audit 10 - reproducible architecture / pipeline diagrams for the report.
Rendered with matplotlib into reports/diagrams/. Mermaid equivalents of two of the
graphs are written alongside as .mmd sources.

Layout notes: box() wraps every line to the box width using the figure width and the
font size, then shrinks the font until the wrapped text fits the box height, so no
diagram can silently overflow.
"""
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

D = Path('reports/diagrams'); D.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans'})

PAL = dict(
    data='#DCE9F5', data_e='#2E86AB',
    proc='#E4EFE6', proc_e='#2E7D5B',
    model='#F6E3D8', model_e='#C77700',
    out='#EFE3F2', out_e='#6A4C93',
    dead='#F4E2E0', dead_e='#B3382C',
    ghost='#EEEEEE', ghost_e='#9CA3AF',
)
FIGW = [9.2]   # current figure width in inches, set by canvas()
FIGH = [5.0]


def _wrap(text, w, fs):
    """Wrap each explicit line to the number of characters that fit in width w."""
    max_chars = max(8, int(w * FIGW[0] * 72 / (0.66 * fs)))
    out = []
    for ln in text.split('\n'):
        out.extend(textwrap.wrap(ln, max_chars) or [''])
    return out


def box(ax, x, y, w, h, text, kind='proc', fs=7.5, bold_first=True, ls='solid', align='center'):
    fc, ec = PAL[kind], PAL[kind + '_e']
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.015',
                                fc=fc, ec=ec, lw=1.2, linestyle=ls, zorder=2))
    lines = _wrap(text, w * 0.94, fs)
    # shrink until the wrapped block fits vertically (line height ~1.45 * fs points)
    while fs > 4.6:
        need = len(lines) * 1.42 * fs / 72 / FIGH[0]
        if need <= h * 0.94:
            break
        fs -= 0.3
        lines = _wrap(text, w * 0.94, fs)
    lh = 1.42 * fs / 72 / FIGH[0]
    top = y + h / 2 + (len(lines) * lh) / 2 - lh * 0.72
    for i, ln in enumerate(lines):
        if align == 'center':
            ax.text(x + w / 2, top - i * lh, ln, ha='center', va='center', fontsize=fs,
                    fontweight='bold' if i == 0 and bold_first else 'normal', color='#111', zorder=3)
        else:
            ax.text(x + w * 0.04, top - i * lh, ln, ha='left', va='center', fontsize=fs,
                    fontweight='bold' if i == 0 and bold_first else 'normal', color='#111', zorder=3)
    return (x, y, w, h)


def arrow(ax, a, b, side='r2l', color='#444', ls='-', rad=0.0):
    ax_, ay, aw, ah = a
    bx, by, bw, bh = b
    pts = {
        'r2l': ((ax_ + aw, ay + ah / 2), (bx, by + bh / 2)),
        'l2r': ((ax_, ay + ah / 2), (bx + bw, by + bh / 2)),
        'b2t': ((ax_ + aw / 2, ay), (bx + bw / 2, by + bh)),
        't2b': ((ax_ + aw / 2, ay + ah), (bx + bw / 2, by)),
        'r2t': ((ax_ + aw, ay + ah / 2), (bx + bw / 2, by + bh)),
        'b2l': ((ax_ + aw / 2, ay), (bx, by + bh / 2)),
        'b2r': ((ax_ + aw / 2, ay), (bx + bw, by + bh / 2)),
    }[side]
    ax.add_patch(FancyArrowPatch(pts[0], pts[1], arrowstyle='-|>', mutation_scale=11,
                                 lw=1.1, color=color, linestyle=ls,
                                 connectionstyle=f'arc3,rad={rad}', zorder=1))


def canvas(w, h, title, sub=None):
    FIGW[0], FIGH[0] = w, h
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.text(0.5, 1.0, title, ha='center', va='top', fontsize=11, fontweight='bold')
    if sub:
        ax.text(0.5, 1.0 - 30 / 72 / h, sub, ha='center', va='top', fontsize=7.5, color='#555')
    return fig, ax


def legend(ax, items, y=0.012, fs=6.8):
    x = 0.02
    for lab, kind in items:
        ax.add_patch(Rectangle((x, y), 0.016, 0.020, fc=PAL[kind], ec=PAL[kind + '_e'], lw=1))
        ax.text(x + 0.021, y + 0.010, lab, va='center', fontsize=fs, color='#333')
        x += 0.032 + 0.0078 * len(lab) * (fs / 6.8) * (9.2 / FIGW[0])


def note(ax, x, y, text, color='#333', fs=6.8, w=0.3, style='normal', ha='left'):
    for i, ln in enumerate(_wrap(text, w, fs)):
        ax.text(x, y - i * (1.42 * fs / 72 / FIGH[0]), ln, fontsize=fs, color=color,
                va='center', ha=ha, style=style, zorder=4)


def save(fig, name):
    fig.savefig(D / name, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig); print('  wrote', name)


# =====================================================================  D1 system context
fig, ax = canvas(9.4, 4.9, 'Diagram 1 — System context: what this repository actually is',
                 'A single-machine, notebook-driven offline modelling study. There is no service, no API, no user interface and no database.')
kg = box(ax, .03, .64, .22, .17, 'Kaggle competition\n"Home Credit Default Risk"\n8 CSV tables · 2.4 GB\n(archive dated 2019-12-11)', 'data')
loc = box(ax, .03, .40, .22, .15, 'Local disk\ndata/raw/… read with pandas\nno database, no network call', 'data')
nb = box(ax, .32, .40, .26, .41,
         'Analyst workstation\nWindows 11 · Python 3.13 · .venv\nVS Code + Jupyter kernel\n \n'
         '01_EDA → 02_Preprocessing →\n03_Modeling → 04_SHAP\n \nexecuted manually, cell by cell', 'proc', fs=7.4)
art = box(ax, .66, .64, .31, .17, 'Artefacts written to disk\n7 × .joblib models (88 MB)\n8 × processed CSV (0.77 GB)\n23 PNG figures · 8 result tables', 'out')
rep = box(ax, .66, .40, .31, .15, 'Human consumer\nthe analyst or a reviewer reads the\nnotebook outputs and the PNGs', 'out')
gh = box(ax, .27, .09, .46, .21,
         'NOT PRESENT anywhere in the repository\nno REST / Flask / FastAPI service   ·   no Streamlit or Dash dashboard\n'
         'no database or ORM   ·   no Docker, CI or test suite\nno scoring script, batch job or command-line entry point', 'dead', fs=7.2)
arrow(ax, kg, nb, 'r2l'); arrow(ax, loc, nb, 'r2l')
arrow(ax, nb, art, 'r2l'); arrow(ax, art, rep, 'b2t')
arrow(ax, nb, gh, 'b2t', color=PAL['dead_e'], ls=':')
note(ax, .755, .195, 'the usual next steps were never built', color=PAL['dead_e'], fs=7, w=.24)
legend(ax, [('data', 'data'), ('computation', 'proc'), ('artefact', 'out'), ('absent / not implemented', 'dead')])
save(fig, 'D01_system_context.png')

# =====================================================================  D2 repository map
fig, ax = canvas(10.4, 6.0, 'Diagram 2 — Repository architecture and what each component really does',
                 'Colour shows whether a component participates in producing the results that ship with the project.')
root = box(ax, .38, .845, .24, .044, 'CreditRisk_ML_Project_Full/', 'proc', fs=8.2)
cols = [
    (.012, 'data/  ·  3.9 GB', 'data',
     ['raw/home-credit-default-risk/', '  2.4 GB · 8 Kaggle tables', 'processed/ · 0.77 GB',
      '  8 CSV + scaler + encoders', 'features/feature_names.json', '  153 feature names',
      'home-credit-default-risk.zip', '  0.7 GB duplicate of raw/']),
    (.210, 'notebooks/  ·  9.4 MB', 'proc',
     ['01_EDA.ipynb — 38 cells', '02_Preprocessing.ipynb — 37', '03_Modeling.ipynb — 41',
      '04_SHAP_Interpretability — 29', 'catboost_info/ — training log', '', 'THE ONLY CODE THAT RAN']),
    (.408, 'src/  ·  154 KB', 'dead',
     ['data_processing.py — 4 classes', 'feature_engineering.py — 6', 'modeling.py — 7 classes',
      'evaluation.py — 6 classes', 'visualization.py — 5 classes', '',
      'imported by nb 02 and 03', 'but never actually called']),
    (.606, 'models/  ·  88 MB', 'model',
     ['best_model.joblib   ┐ identical', 'lightgbm.joblib      ┘ MD5', 'random_forest.joblib — 88 MB',
      'xgboost.joblib — 1.3 MB', 'catboost.joblib — 0.35 MB', 'decision_tree.joblib — 0.1 MB',
      'logistic_regression.joblib — 6 KB']),
    (.804, 'reports/  ·  8.6 MB', 'out',
     ['figures/ — 23 PNG', 'results/ — 8 tables + 4 PNG', '', 'added by this audit:',
      '  evidence/  tables/  diagrams/', '  figures_new/  logs/', '  report_sources/']),
]
for x, title, kind, items in cols:
    b = box(ax, x, .745, .184, .085, title, kind, fs=7.6)
    arrow(ax, root, b, 'b2t')
    for i, it in enumerate(items):
        bold = it.isupper() and it != ''
        ax.text(x + .004, .715 - i * .0295, ('• ' + it) if it and not it.startswith(' ') else it,
                fontsize=6.0, va='top', color=PAL['dead_e'] if bold else '#333',
                fontweight='bold' if bold else 'normal')
misc = box(ax, .012, .175, .38, .175,
           'Root-level scripts and documentation\nconfig.py — 226 lines, imported by nothing\n'
           'examples.py — 457 lines, 6 demo functions behind an input() prompt\n'
           'README · QUICKSTART · COMMANDS · PROJECT_SUMMARY ·\nGUIDE_INSTALLATION · FICHIERS_A_PARTAGER (6 documents, French)', 'dead', fs=7)
inst = box(ax, .408, .175, .28, .175,
           'Distribution helpers\nINSTALLER.bat · install.sh · CREER_ARCHIVE.bat\n'
           'requirements.txt (== pins) and requirements_share.txt (>= ranges)\n'
           'two conflicting dependency specifications', 'ghost', fs=7)
absent = box(ax, .704, .175, .284, .175,
             'Absent from the repository\ntests/ · Dockerfile · CI configuration\n.git/ · pyproject.toml · Makefile\n'
             'no application, API or scoring script', 'dead', fs=7)
note(ax, .5, .105, 'Execution reality: the four notebooks are the entire working pipeline. src/, config.py and '
     'examples.py are a parallel, unexercised implementation of the same ideas.',
     fs=7.6, w=.96, style='italic', ha='center')
legend(ax, [('data', 'data'), ('code that ran', 'proc'), ('model artefact', 'model'),
            ('output', 'out'), ('unused or absent', 'dead'), ('packaging', 'ghost')], y=.025)
save(fig, 'D02_repository_map.png')

# =====================================================================  D3 data pipeline
fig, ax = canvas(9.6, 4.6, 'Diagram 3 — Data pipeline: what is read, what is ignored, what is written',
                 'Seven of the eight Kaggle tables ship with the project and are never opened by any notebook or module.')
used = box(ax, .02, .62, .21, .14, 'application_train.csv\n307,511 × 122 · 166 MB\nthe only table ever read', 'data')
unused = box(ax, .02, .12, .21, .38,
             'Never loaded\nbureau.csv — 1.72 M rows\nbureau_balance.csv — 27.3 M\ncredit_card_balance.csv — 3.84 M\n'
             'installments_payments.csv — 13.6 M\nPOS_CASH_balance.csv — 10.0 M\nprevious_application.csv — 1.67 M\n'
             'application_test.csv — 48,744\nsample_submission.csv', 'dead', fs=6.9)
pre = box(ax, .28, .55, .19, .23, '02_Preprocessing\ndrop 17 columns >60% NA\nimpute · fix sentinel\nencode · +12 features\n122 → 153 features', 'proc', fs=7.2)
spl = box(ax, .53, .63, .16, .13, 'Stratified split\n70 / 15 / 15 · seed 42', 'proc')
sca = box(ax, .53, .44, .16, .13, 'RobustScaler\nfitted on train only', 'proc')
smo = box(ax, .53, .21, .16, .16, 'SMOTE on train\n215,257 → 395,760\nwritten to disk', 'dead', fs=7)
outp = box(ax, .745, .47, .24, .31,
           'data/processed/\nX_train_scaled.csv — 234 MB\nX_val_scaled.csv — 50 MB\nX_test_scaled.csv — 50 MB\n'
           'y_train · y_val · y_test\nscaler.joblib\nlabel_encoders.joblib\nfeature_names.json', 'out', fs=6.9)
dead2 = box(ax, .745, .21, .24, .16, 'X_train_balanced.csv — 475 MB\ny_train_balanced.csv\nloaded by 03_Modeling,\nnever fitted on', 'dead', fs=7)
arrow(ax, used, pre, 'r2l'); arrow(ax, pre, spl, 'r2l'); arrow(ax, spl, sca, 'b2t')
arrow(ax, sca, smo, 'b2t'); arrow(ax, sca, outp, 'r2l'); arrow(ax, smo, dead2, 'r2l')
arrow(ax, unused, pre, 'r2l', color=PAL['dead_e'], ls=':', rad=-.15)
note(ax, .245, .555, 'no join is\nwritten anywhere', color=PAL['dead_e'], fs=6.4, w=.11)
legend(ax, [('input data', 'data'), ('step that ran', 'proc'), ('artefact used downstream', 'out'),
            ('produced but unused', 'dead')])
save(fig, 'D03_data_pipeline.png')

# =====================================================================  D4 preprocessing detail
fig, ax = canvas(8.8, 7.4, 'Diagram 4 — Preprocessing in execution order (02_Preprocessing.ipynb)',
                 'Red markers show where statistics are fitted on 100% of the rows before the train/test split is made.')
steps = [
    ('1. Load application_train.csv', '307,511 × 122 · 67 columns contain gaps', 'data', None),
    ('2. Drop columns with more than 60% missing', '17 columns removed → 105 columns remain', 'proc', 'leak'),
    ('3. Impute missing values', 'numeric → median · categorical → "Unknown"', 'proc', 'leak'),
    ('4. Fix the DAYS_EMPLOYED sentinel', '365243 in 55,374 rows (18.0%) → median; ANOMALY flag created', 'proc', 'leak'),
    ('5. Take abs() of every DAYS_* column', 'signs flipped so "days ago" becomes a positive magnitude', 'proc', None),
    ('6. Replace the "XNA" placeholder', 'CODE_GENDER 4 rows · ORGANIZATION_TYPE 55,374 rows', 'proc', None),
    ('7. Encode categoricals by cardinality', '3 binary → label · 10 low-card → one-hot (+38) · 2 high-card → label ⇒ 144 cols', 'proc', 'leak'),
    ('8. Engineer 11 additional features', 'ratios, EXT_SOURCE aggregates, document ratio ⇒ 155 columns', 'proc', None),
    ('9. Drop TARGET and SK_ID_CURR, clean ±inf', 'feature matrix X = 307,511 × 153', 'proc', None),
    ('10. Stratified split 70 / 15 / 15, seed 42', 'train 215,257 · val 46,127 · test 46,127 · 8.07% positive in each', 'model', None),
    ('11. RobustScaler fitted on the training set only', 'median/IQR centring, resistant to the extreme income outliers', 'model', 'ok'),
    ('12. SMOTE applied to the scaled training set', '17,377 → 197,880 positives, giving 395,760 training rows', 'dead', None),
    ('13. Persist everything as CSV and joblib', '0.77 GB of processed data + scaler + encoders + feature names', 'out', None),
]
h = .046; gap = .019; y = .885
prev = None
for t, s, k, mark in steps:
    b = box(ax, .05, y - h, .72, h, t + '\n' + s, k, fs=7)
    if prev:
        arrow(ax, prev, b, 'b2t')
    prev = b
    if mark == 'leak':
        note(ax, .785, y - h / 2, '◀ fitted on ALL rows (pre-split leakage)', color=PAL['dead_e'], fs=6.2, w=.2)
    elif mark == 'ok':
        note(ax, .785, y - h / 2, '◀ correctly fitted on train only', color=PAL['proc_e'], fs=6.2, w=.2)
    y -= h + gap
note(ax, .5, .022, 'Experiment E2 rebuilt steps 2–8 using train-only statistics and refitted the winning model: '
     'test AUC moved by −0.00077. The leakage is real but immaterial at this sample size.',
     fs=7.2, w=.9, style='italic', ha='center')
save(fig, 'D04_preprocessing_pipeline.png')

# =====================================================================  D5 training pipeline
fig, ax = canvas(9.8, 5.6, 'Diagram 5 — Training, selection and evaluation (03_Modeling.ipynb)',
                 'One branch of this notebook raised an exception; the cell that depended on it was never executed.')
inp = box(ax, .02, .66, .165, .15, 'X_train_scaled\n215,257 × 153\ny_train — 8.07% positive', 'data', fs=7.2)
inp2 = box(ax, .02, .45, .165, .13, 'X_train_balanced\n395,760 × 153\nloaded, never used', 'dead', fs=7.2)
mods = box(ax, .225, .52, .19, .30,
           'Six models fitted\nLogistic Regression\nDecision Tree\nRandom Forest\nXGBoost\nLightGBM\nCatBoost\n'
           'imbalance handled by class_weight or scale_pos_weight', 'model', fs=7)
val = box(ax, .455, .62, .16, .18, 'Score on validation\n46,127 rows\nrank by Val_AUC\nthreshold left at 0.50', 'proc', fs=7.2)
tune = box(ax, .455, .28, .16, .22, 'RandomizedSearchCV\n20 candidates × 3 folds\nALL 60 FITS FAILED\n'
           'LightGBMError: "Do not support special JSON characters in feature name"', 'dead', fs=6.7)
tuned = box(ax, .455, .05, .16, .15, '"LightGBM Tuned"\nthe next cell was never\nexecuted — no such\nartefact exists', 'dead', fs=7, ls='dashed')
sel = box(ax, .655, .62, .145, .18, 'Winner\nLightGBM\nVal AUC 0.7663', 'model', fs=7.5)
tst = box(ax, .835, .62, .145, .18, 'Held-out test set\nAUC 0.7711\nrecall 0.678\nprecision 0.180', 'out', fs=7.2)
sav = box(ax, .655, .30, .325, .22, 'Persisted to disk\nbest_model.joblib — byte-identical to lightgbm.joblib\n'
          '6 individual model files\nmodel_comparison_results.csv · test_metrics.csv\n'
          'auc_confidence_intervals.csv · cross_validation_results.csv', 'out', fs=6.8)
arrow(ax, inp, mods, 'r2l'); arrow(ax, mods, val, 'r2l'); arrow(ax, val, sel, 'r2l')
arrow(ax, sel, tst, 'r2l'); arrow(ax, sel, sav, 'b2t')
arrow(ax, mods, tune, 'b2l', color=PAL['dead_e'])
arrow(ax, tune, tuned, 'b2t', color=PAL['dead_e'], ls=':')
note(ax, .02, .30, 'A side branch also ran a 5-fold cross-validation, but on a 30,000-row slice and for only three '
     'of the six models. LightGBM\'s row in cross_validation_results.csv is a single validation score with '
     'std = 0 — it is not a cross-validated result and must not be read as one.',
     fs=6.7, w=.20)
legend(ax, [('input', 'data'), ('modelling step', 'proc'), ('model', 'model'), ('result', 'out'),
            ('failed / unused', 'dead')], y=.005)
save(fig, 'D05_training_pipeline.png')

# =====================================================================  D6 inference path
fig, ax = canvas(9.6, 4.6, 'Diagram 6 — The inference path that exists, and the six pieces missing for production',
                 'Scoring one new applicant today means re-deriving thirteen preprocessing steps by hand from a notebook.')
a = box(ax, .02, .66, .16, .19, 'New applicant\n122 raw fields', 'data', fs=7.4)
b = box(ax, .21, .66, .185, .19, 'Preprocessing\nno saved pipeline object;\nsteps 2–9 must be re-coded\nfrom the notebook', 'dead', fs=7)
c = box(ax, .425, .66, .155, .19, 'scaler.joblib\nlabel_encoders.joblib\nfeature_names.json\n(these do exist)', 'out', fs=7)
e = box(ax, .61, .66, .155, .19, 'best_model.joblib\nLGBMClassifier\n300 trees · depth 6', 'model', fs=7.2)
f = box(ax, .795, .66, .185, .19, 'Output score\nrange 0.0097 – 0.938\nmean 0.392 vs a true\nbase rate of 0.081', 'out', fs=7)
for u, v in [(a, b), (b, c), (c, e), (e, f)]:
    arrow(ax, u, v, 'r2l')
note(ax, .02, .60, 'Missing before this model could score a real applicant:', fs=8.2, w=.6)
miss = [
    ('1  a serialised end-to-end pipeline', 'the 13 preprocessing steps live only inside notebook cells'),
    ('2  probability calibration', 'class_weight="balanced" inflates the score ~4.9× (Brier 0.184)'),
    ('3  a business-justified cut-off', '0.50 is a library default, not a credit-policy decision'),
    ('4  an input contract and validation', 'nothing checks column order, dtypes, ranges or unseen categories'),
    ('5  a service, batch scorer or interface', 'no API, CLI, dashboard or scoring script exists in the repository'),
    ('6  monitoring, versioning and logging', 'no model registry, no drift detection, no prediction store'),
]
for i, (t, s) in enumerate(miss):
    yy = .505 - i * .083
    ax.add_patch(Rectangle((.02, yy - .033), .96, .066, fc=PAL['dead'], ec=PAL['dead_e'], lw=.8))
    ax.text(.033, yy, t, fontsize=7.4, fontweight='bold', va='center', color='#111')
    ax.text(.375, yy, s, fontsize=7.0, va='center', color='#333')
save(fig, 'D06_inference_path.png')

# =====================================================================  D7 artefact provenance
fig, ax = canvas(9.6, 4.8, 'Diagram 7 — Artefact provenance: which notebook produced which file',
                 'Two figures on disk have no producing cell in the current notebooks, and one expected figure was never written.')
n1 = box(ax, .02, .755, .185, .095, '01_EDA.ipynb', 'proc', fs=7.6)
n2 = box(ax, .02, .585, .185, .095, '02_Preprocessing.ipynb', 'proc', fs=7.4)
n3 = box(ax, .02, .335, .185, .095, '03_Modeling.ipynb', 'proc', fs=7.6)
n4 = box(ax, .02, .115, .185, .095, '04_SHAP_\nInterpretability.ipynb', 'proc', fs=7.2)
o1 = box(ax, .255, .715, .32, .175, 'figures 01–09 and 11\n(figure 10 was never written)\neda_config.json\nstatistical_tests.csv', 'out', fs=7)
o2 = box(ax, .255, .545, .32, .175, '8 processed CSV files\nscaler.joblib · label_encoders.joblib\nfeature_names.json', 'out', fs=7)
o3 = box(ax, .255, .285, .32, .21, '7 model .joblib files\nmodel_comparison_results.csv · test_metrics.csv\n'
         'auc_confidence_intervals.csv/.png\ncross_validation_results.csv/.png\n'
         'learning_curves.png · model_comparison.png\nroc_pr_curves.png · confusion_matrix.png', 'out', fs=6.5)
o4 = box(ax, .255, .055, .32, .21, 'feature_importance.csv/.png\nshap_feature_importance.csv\ninterpretability_summary.json\n'
         'shap_dependence_plots · shap_decision_plot\nshap_waterfall_high_risk / _low_risk\nshap_by_risk_group · top_features_effect', 'out', fs=6.5)
miss10 = box(ax, .635, .655, .345, .21, 'FIGURE THAT WAS NEVER WRITTEN\n10_ext_source_analysis.png\n\n'
             'Its cell ran against the 1,000-row synthetic fallback frame, found no EXT_SOURCE column, '
             'printed a warning and skipped the save.', 'dead', fs=6.8)
orph = box(ax, .635, .29, .345, .21, 'ORPHANED FIGURES ON DISK\nshap_waterfall_examples.png\nshap_force_high_risk.png\n\n'
           'No cell in any current notebook writes these filenames. They survive from an earlier revision '
           'of notebook 04.', 'dead', fs=6.8)
for a_, b_ in [(n1, o1), (n2, o2), (n3, o3), (n4, o4)]:
    arrow(ax, a_, b_, 'r2l')
arrow(ax, o1, miss10, 'r2l', color=PAL['dead_e'], ls=':')
arrow(ax, o4, orph, 'r2l', color=PAL['dead_e'], ls=':', rad=.18)
save(fig, 'D07_artifact_provenance.png')

# =====================================================================  D8 execution forensics
fig, ax = canvas(9.6, 4.4, 'Diagram 8 — Notebook execution-state forensics',
                 'Execution counters and stored output values prove the notebooks were never run top-to-bottom in a single session.')
rows = [
    ('01_EDA.ipynb', 'every execution counter cleared (None)',
     'Cells 10, 12, 18, 33, 35 and 37 report the real data (307,511 rows, 8.07% default). Cells 27, 29 and 31 '
     'report the 1,000-row synthetic fallback frame: DAYS_EMPLOYED max = −2, "no EXT_SOURCE variable found", '
     'default rate 7.90%. Two different sessions are interleaved inside one file.', 'dead'),
    ('02_Preprocessing.ipynb', 'counters 41 … 72, non-contiguous',
     'Cell 9 carries counter 41 and cell 26 carries counter 50, both out of order with their neighbours. '
     'Cell 34 — the cell that saves 0.77 GB of data — has no counter at all, yet its output is stored. '
     'The file ends on a "Kernel crashed" marker.', 'dead'),
    ('03_Modeling.ipynb', 'counters 2 … 10, then all None',
     'Cells 2–10 come from one run and cells 19 onward from a later one. LightGBM\'s training time is 7.23 s in '
     'cell 15 but 5.27 s in the results table printed later: two different fits are displayed side by side in '
     'the same document.', 'dead'),
    ('04_SHAP_Interpretability.ipynb', 'counters 2 … 15, contiguous',
     'The only notebook whose stored outputs are internally consistent with one ordered execution.', 'proc'),
]
y = .845
for name, cnt, det, k in rows:
    box(ax, .02, y - .175, .225, .165, name + '\n' + cnt, k, fs=7.2)
    ax.add_patch(Rectangle((.265, y - .175), .715, .165, fc='#FAFAFA', ec='#DDDDDD', lw=.8))
    note(ax, .278, y - .0925, det, fs=6.8, w=.70)
    y -= .195
note(ax, .5, .045, 'Consequence: the stored notebook outputs cannot all be true at the same time. Only the artefacts '
     'on disk — the model files and the processed CSVs — were independently re-executed and verified for this report.',
     fs=7.2, w=.94, style='italic', ha='center')
save(fig, 'D08_execution_forensics.png')

# ---------------------------------------------------------------- mermaid sources
(D / 'D03_data_pipeline.mmd').write_text(textwrap.dedent('''
flowchart LR
  A["application_train.csv<br/>307,511 x 122"] --> B["02_Preprocessing<br/>drop 17 / impute / encode<br/>+12 engineered = 153 features"]
  U["7 other Kaggle tables<br/>bureau, previous_application, ...<br/>NEVER LOADED"]:::dead -.-> B
  B --> C["Stratified split 70/15/15<br/>seed 42"]
  C --> D["RobustScaler<br/>fit on train only"]
  D --> E["data/processed/*.csv<br/>0.77 GB"]
  D --> F["SMOTE 215,257 -> 395,760"]:::dead
  F --> G["X_train_balanced.csv 475 MB<br/>loaded but never fitted on"]:::dead
  classDef dead fill:#F4E2E0,stroke:#B3382C;
''').strip(), encoding='utf-8')
(D / 'D05_training_pipeline.mmd').write_text(textwrap.dedent('''
flowchart LR
  X["X_train_scaled 215,257 x 153"] --> M{"6 models fitted<br/>class_weight / scale_pos_weight"}
  M --> V["validation 46,127<br/>rank by AUC, threshold 0.50"]
  M -.-> T["RandomizedSearchCV<br/>ALL 60 FITS FAILED"]:::dead
  T -.-> TT["'LightGBM Tuned'<br/>never executed"]:::dead
  V --> W["Winner: LightGBM<br/>Val AUC 0.7663"]
  W --> S["Test AUC 0.7711<br/>recall 0.678 precision 0.180"]
  W --> P["best_model.joblib<br/>= lightgbm.joblib (same MD5)"]
  classDef dead fill:#F4E2E0,stroke:#B3382C;
''').strip(), encoding='utf-8')
print('  wrote mermaid sources')
print('\nAll diagrams written to reports/diagrams/')
