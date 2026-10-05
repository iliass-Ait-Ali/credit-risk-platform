# 🚀 Guide d'Installation - Projet Credit Risk ML

## 📦 Contenu du Package

Ce projet utilise des **chemins relatifs** - il fonctionne sur n'importe quel PC sans modification !

```
copilote analytics project/
├── 📂 data/
│   ├── raw/home-credit-default-risk/    ← Données brutes Kaggle
│   ├── processed/                        ← Données prétraitées (générées)
│   └── features/                         ← Features engineered
├── 📂 notebooks/                         ← 4 Notebooks Jupyter
│   ├── 01_EDA.ipynb                      ← Analyse exploratoire
│   ├── 02_Preprocessing.ipynb            ← Prétraitement
│   ├── 03_Modeling.ipynb                 ← Modélisation (6 modèles)
│   └── 04_SHAP_Interpretability.ipynb    ← Interprétabilité SHAP
├── 📂 models/                            ← Modèles entraînés (.joblib)
├── 📂 reports/                           ← Rapports et figures
├── 📂 src/                               ← Code source Python
├── requirements_share.txt                ← Dépendances
└── README.md                             ← Documentation
```

---

## ⚡ Installation Rapide (5 minutes)

### Étape 1: Prérequis
- Python 3.10+ installé
- Git (optionnel)

### Étape 2: Créer l'environnement virtuel

```bash
# Ouvrir un terminal dans le dossier du projet
cd "copilote analytics project"

# Créer l'environnement virtuel
python -m venv .venv

# Activer l'environnement (Windows)
.venv\Scripts\activate

# Activer l'environnement (Mac/Linux)
source .venv/bin/activate
```

### Étape 3: Installer les dépendances

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Étape 4: Télécharger les données (si pas incluses)

**Option A: Données incluses dans le package**
Si le dossier `data/raw/home-credit-default-risk/` contient déjà les fichiers CSV, passez à l'étape 5.

**Option B: Télécharger depuis Kaggle**
1. Créer un compte sur [Kaggle](https://www.kaggle.com)
2. Aller sur: https://www.kaggle.com/c/home-credit-default-risk/data
3. Télécharger tous les fichiers CSV
4. Les placer dans `data/raw/home-credit-default-risk/`

**Fichiers nécessaires:**
- `application_train.csv` (307 MB) ← **OBLIGATOIRE**
- `application_test.csv` (48 MB)
- `bureau.csv` (228 MB)
- `bureau_balance.csv` (1.1 GB)
- `credit_card_balance.csv` (580 MB)
- `installments_payments.csv` (1.4 GB)
- `POS_CASH_balance.csv` (590 MB)
- `previous_application.csv` (428 MB)
- `HomeCredit_columns_description.csv`
- `sample_submission.csv`

### Étape 5: Lancer Jupyter

```bash
jupyter notebook
```

Ou ouvrir dans VS Code avec l'extension Jupyter.

---

## 📓 Ordre d'Exécution des Notebooks

**IMPORTANT:** Exécuter les notebooks dans l'ordre suivant:

| # | Notebook | Durée estimée | Description |
|---|----------|---------------|-------------|
| 1 | `01_EDA.ipynb` | ~5 min | Analyse exploratoire des données |
| 2 | `02_Preprocessing.ipynb` | ~10 min | Nettoyage, encoding, SMOTE |
| 3 | `03_Modeling.ipynb` | ~15 min | Entraînement de 6 modèles |
| 4 | `04_SHAP_Interpretability.ipynb` | ~5 min | Interprétabilité SHAP |

**Note:** Le notebook 02 génère les fichiers preprocessed nécessaires pour 03 et 04.

---

## 🎯 Résultats Attendus

### Modèles Entraînés
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- **LightGBM** ← Meilleur modèle (AUC: 0.77)
- CatBoost

### Métriques du Meilleur Modèle (LightGBM)
| Métrique | Score |
|----------|-------|
| AUC ROC | 0.7711 |
| Recall | 0.6778 |
| Precision | 0.1797 |
| F1 Score | 0.28 |

---

## 🔧 Résolution des Problèmes Courants

### Erreur: Module not found
```bash
pip install <nom_du_module>
```

### Erreur: SHAP/Numba incompatible
```bash
pip install numpy<2.4 shap==0.44.0
```

### Erreur: Mémoire insuffisante
- Fermer les autres applications
- Réduire la taille des échantillons dans les notebooks
- Utiliser un sous-ensemble des données

### Kernel crash
- Redémarrer le kernel
- Exécuter les cellules une par une

---

## 📞 Contact

Si tu as des questions, contacte-moi !

**Auteur:** [Ton nom]
**Date:** Janvier 2026
**Email:** [ton.email@example.com]

---

## 📚 Ressources Utiles

- [Documentation Scikit-learn](https://scikit-learn.org/stable/)
- [Documentation LightGBM](https://lightgbm.readthedocs.io/)
- [Documentation SHAP](https://shap.readthedocs.io/)
- [Kaggle Competition](https://www.kaggle.com/c/home-credit-default-risk)

---

**Bonne analyse ! 🎉**
