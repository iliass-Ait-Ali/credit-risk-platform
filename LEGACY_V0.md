# LEGACY V0 — inventory and quarantine

Two systems live in this repository:

- **Legacy V0** — the original notebook study, plus the forensic-audit evidence generated from
  it. Frozen. Read-only. Never overwritten.
- **Modern Platform V2** — everything under `src/credit_risk/`, `scripts/`, `configs/`,
  `tests/`, and `reports/baseline/`.

Nothing from V0 has been deleted, moved or rewritten (ADR-001). This file says which is which.

---

## 1. Ownership map

| Path | Owner | Status | May V2 write here? |
| --- | --- | --- | --- |
| `notebooks/01_EDA.ipynb` … `04_SHAP_Interpretability.ipynb` | V0 | frozen evidence | no |
| `notebooks/catboost_info/` | V0 | training residue | no |
| `src/data_processing.py`, `evaluation.py`, `feature_engineering.py`, `modeling.py`, `visualization.py`, `__init__.py` | V0 | mostly dead code (see §3) | no |
| `config.py` | V0 | dead — imported by nothing | no |
| `examples.py` | V0 | demo script; its documented end-to-end example raises `ValueError` | no |
| `data/raw/home-credit-default-risk/*.csv` | shared | **immutable input** | no |
| `data/home-credit-default-risk.zip` | shared | original download (688 MB) | no |
| `data/processed/*.csv`, `*.joblib` | V0 | frozen split + encoders/scaler | no |
| `data/features/feature_names.json` | V0 | the 153 V0 feature names | no |
| `models/*.joblib` | V0 | six fitted estimators | no |
| `reports/figures/`, `reports/results/` | V0 | original outputs | no |
| `reports/evidence/`, `reports/tables/`, `reports/diagrams/`, `reports/figures_new/`, `reports/logs/`, `reports/report_sources/` | audit | forensic-audit evidence | no |
| `reports/FINAL_PROJECT_REPORT.{pdf,docx}` | audit | Part A — legacy forensic audit | no |
| `README.md`, `PROJECT_SUMMARY.md`, `QUICKSTART.md`, `COMMANDS.md`, `GUIDE_INSTALLATION.md`, `FICHIERS_A_PARTAGER.md` | V0 | **stale — contradicted in ~10 places** | rewritten in Phase 34 |
| `requirements.txt`, `requirements_share.txt` | V0 | conflicting pins, superseded by `pyproject.toml` (ADR-009) | no |
| `INSTALLER.bat`, `install.sh`, `CREER_ARCHIVE.bat` | V0 | legacy installers | no |
| `data/{bronze,silver,gold}/` | V2 | Phase 2 | yes |
| `src/credit_risk/`, `scripts/`, `configs/`, `tests/` | V2 | platform | yes |
| `reports/baseline/` | V2 | Phase 1 output | yes |

**Enforcement.** `credit_risk.data.legacy` is the only V2 module that touches V0 artefacts, and
it only reads. V2 writes go to `data/{bronze,silver,gold}/`, `artifacts/`, and
`reports/<phase>/` — never to `data/processed/`, `models/`, `reports/figures/` or
`reports/results/`.

---

## 2. The frozen V0 artefacts that the baseline depends on

| Artefact | Shape / size | SHA-256 (first 16) |
| --- | --- | --- |
| `data/processed/X_train_scaled.csv` | 215,257 × 153 | `afbf2c83ca06f01c` |
| `data/processed/X_val_scaled.csv` | 46,127 × 153 | `9b033f08a5b71163` |
| `data/processed/X_test_scaled.csv` | 46,127 × 153 | `e4b7bc79020a470a` |
| `data/processed/y_train.csv` | 215,257 | `16063e339019064c` |
| `data/processed/y_val.csv` | 46,127 | `d5946a5c8bf696b3` |
| `data/processed/y_test.csv` | 46,127 | `63ea1fd32fdd1ed5` |
| `models/best_model.joblib` | LGBMClassifier, 1.03 MB | `12ac0b33443cf348` |

Full digests: `reports/baseline/baseline_metrics.json`. If any digest changes, the frozen
baseline is no longer the baseline and `scripts/reproduce_baseline.py` must be re-run and its
result re-examined before anything else is trusted.

Also frozen but **not** used by the baseline:

- `data/processed/X_train_balanced.csv` / `y_train_balanced.csv` (475 MB + 1.2 MB) — the SMOTE
  output that V0 generated and never trained on.
- `data/processed/scaler.joblib`, `label_encoders.joblib` — the only preprocessing statistics V0
  persisted; insufficient to rebuild the inference path (imputation medians were never saved).

---

## 3. State of the legacy `src/` modules

Smoke-tested by the audit (`reports/tables/src_module_smoketest.csv`): 44 of 46 entry points
import and execute, but the two that matter fail.

| Component | State |
| --- | --- |
| `DataLoader.load_application_data` | works |
| `DataLoader.load_application_train` | **does not exist** — yet `02_Preprocessing` calls it |
| `DataLoader.load_bureau_data` | works, **never called** — the relational tables were never loaded |
| `FeatureEngineeringPipeline.apply_all_transformations` | works in isolation |
| documented end-to-end example (`examples.py` Example 1) | **fails**: `ValueError: could not convert string to float: '25-35'` — `AGE_GROUP` is categorical and never encoded |
| `DataSplitter` default | 60/20/20 — **diverges** from the 70/15/15 the notebooks and `config.py` use |
| `CREDIT_DURATION_YEARS` | `AMT_CREDIT/(AMT_ANNUITY*12+1)` — **diverges** from the notebook's `AMT_CREDIT/(AMT_ANNUITY+1)` |
| `config.py` | imported by no notebook and no module; the notebooks hard-code their own values |

None of this is repaired. It is preserved as the "before" evidence of the transformation, and
V2 re-implements the needed behaviour cleanly in `src/credit_risk/` with tests.

---

## 4. What V0 got right

Worth stating plainly, because the audit is otherwise unflattering:

- The stratified 70/15/15 split is correct and the class balance is preserved across all three
  parts.
- The `RobustScaler` **is** fitted on train only — the scaling step has no leakage.
- Six model families were genuinely trained, persisted and compared on identical data.
- The headline metrics are honest: every documented number reproduces exactly.
- SHAP interpretability was genuinely run (`TreeExplainer`, 500 test rows).
- Bootstrap AUC confidence intervals were computed, which most portfolio projects skip.

The V0 champion is therefore retained as a **verified ranking baseline** that V2 must beat on
discrimination *and* on everything V0 did not do at all.
