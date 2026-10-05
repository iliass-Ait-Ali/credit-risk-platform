# =============================================================================
# FICHIERS À PARTAGER - Projet Credit Risk ML
# =============================================================================

## 📦 FICHIERS ESSENTIELS (OBLIGATOIRES)
## Taille estimée sans données brutes: ~100 MB
## Taille avec données brutes: ~5 GB

### Structure à envoyer:
```
copilote analytics project/
│
├── 📂 data/
│   ├── 📂 raw/
│   │   └── 📂 home-credit-default-risk/
│   │       ├── application_train.csv     ← 307 MB (OBLIGATOIRE)
│   │       ├── application_test.csv      ← 48 MB
│   │       ├── bureau.csv                ← 228 MB
│   │       ├── bureau_balance.csv        ← 1.1 GB (optionnel)
│   │       ├── credit_card_balance.csv   ← 580 MB (optionnel)
│   │       ├── installments_payments.csv ← 1.4 GB (optionnel)
│   │       ├── POS_CASH_balance.csv      ← 590 MB (optionnel)
│   │       ├── previous_application.csv  ← 428 MB (optionnel)
│   │       └── HomeCredit_columns_description.csv
│   │
│   ├── 📂 processed/                      ← Données générées
│   │   ├── X_train_scaled.csv
│   │   ├── X_val_scaled.csv
│   │   ├── X_test_scaled.csv
│   │   ├── y_train.csv
│   │   ├── y_val.csv
│   │   ├── y_test.csv
│   │   ├── X_train_balanced.csv
│   │   ├── y_train_balanced.csv
│   │   ├── scaler.joblib
│   │   ├── label_encoders.joblib
│   │   └── eda_config.json
│   │
│   └── 📂 features/
│       └── feature_names.json
│
├── 📂 notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03_Modeling.ipynb
│   └── 04_SHAP_Interpretability.ipynb
│
├── 📂 models/
│   ├── best_model.joblib
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   ├── xgboost.joblib
│   ├── lightgbm.joblib
│   └── catboost.joblib
│
├── 📂 reports/
│   ├── 📂 figures/
│   │   └── *.png (graphiques)
│   └── 📂 results/
│       ├── model_comparison_results.csv
│       ├── test_metrics.csv
│       ├── feature_importance.csv
│       └── *.csv (autres résultats)
│
├── 📂 src/
│   ├── __init__.py
│   ├── data_processing.py
│   ├── feature_engineering.py
│   ├── modeling.py
│   ├── evaluation.py
│   └── visualization.py
│
├── README.md
├── GUIDE_INSTALLATION.md        ← NOUVEAU
├── requirements_share.txt       ← NOUVEAU
├── INSTALLER.bat               ← NOUVEAU (Windows)
├── install.sh                  ← NOUVEAU (Mac/Linux)
├── config.py
└── .gitignore
```

# =============================================================================
# OPTIONS DE PARTAGE
# =============================================================================

## OPTION 1: Version LÉGÈRE (~100 MB)
## Pour: Email, clé USB limitée
## Exclure:
- data/raw/                    (télécharger depuis Kaggle)
- data/processed/              (regénérer avec notebook 02)
- models/                      (regénérer avec notebook 03)
- .venv/                       (créer avec install script)
- __pycache__/

## OPTION 2: Version COMPLÈTE SANS RAW (~200 MB)
## Pour: Envoi facile
## Exclure:
- data/raw/                    (télécharger depuis Kaggle)
- .venv/

## OPTION 3: Version COMPLÈTE (~5 GB)
## Pour: Clé USB, Google Drive
## Inclure tout sauf:
- .venv/
- __pycache__/

# =============================================================================
# COMMANDES POUR CRÉER L'ARCHIVE
# =============================================================================

## Windows (PowerShell) - Version légère:
Compress-Archive -Path notebooks, src, requirements_share.txt, GUIDE_INSTALLATION.md, INSTALLER.bat, README.md, config.py -DestinationPath "CreditRisk_ML_Light.zip"

## Windows (PowerShell) - Version complète (sans raw et venv):
$exclude = @('.venv', 'data\raw', '__pycache__', 'catboost_info')
Get-ChildItem -Exclude $exclude | Compress-Archive -DestinationPath "CreditRisk_ML_Full.zip"

## Mac/Linux:
zip -r CreditRisk_ML.zip . -x "*.venv*" -x "*__pycache__*" -x "*data/raw*"

# =============================================================================
# SERVICES DE PARTAGE RECOMMANDÉS
# =============================================================================

## Pour fichiers < 100 MB:
- WeTransfer (gratuit): https://wetransfer.com
- Email avec pièce jointe

## Pour fichiers > 100 MB:
- Google Drive (15 GB gratuit)
- OneDrive (5 GB gratuit)
- Dropbox (2 GB gratuit)
- Mega (20 GB gratuit): https://mega.nz

## Pour code source uniquement:
- GitHub (repos privés gratuits)
- GitLab
- Bitbucket
