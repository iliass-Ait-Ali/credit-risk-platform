# 📊 Projet de Prédiction du Risque de Défaut de Crédit

## 🎯 Résumé du Projet

Ce projet implémente une solution complète de Machine Learning pour prédire le risque de défaut de crédit, basé sur le dataset Home Credit Default Risk de Kaggle.

**Date de création:** Janvier 2026  
**Statut:** En développement  
**Niveau:** Avancé

---

## 📁 Structure du Projet Créée

```
copilote analytics project/
│
├── 📄 README.md                    ✅ Documentation principale
├── 📄 QUICKSTART.md               ✅ Guide de démarrage rapide
├── 📄 requirements.txt             ✅ Dépendances Python
├── 📄 .gitignore                   ✅ Fichiers à ignorer
│
├── 📂 data/                        ✅ Données du projet
│   ├── raw/                        → Données brutes (à télécharger)
│   ├── processed/                  → Données traitées
│   └── features/                   → Features engineered
│
├── 📂 notebooks/                   ✅ Notebooks Jupyter
│   └── 01_EDA.ipynb               ✅ Analyse exploratoire complète
│
├── 📂 src/                         ✅ Code source Python
│   ├── __init__.py                ✅ Package Python
│   ├── data_processing.py         ✅ Traitement des données
│   ├── feature_engineering.py     ✅ Création de features
│   ├── modeling.py                ✅ Modèles ML
│   ├── evaluation.py              ✅ Évaluation des modèles
│   └── visualization.py           ✅ Visualisations
│
├── 📂 models/                      ✅ Modèles sauvegardés
├── 📂 reports/                     ✅ Rapports et résultats
│   ├── figures/                    → Visualisations générées
│   └── results/                    → Tableaux de résultats
```

---

## ✅ Ce qui a été créé

### 1. **Configuration et Documentation**
- ✅ README.md complet avec description du projet
- ✅ QUICKSTART.md avec guide de démarrage détaillé
- ✅ requirements.txt avec toutes les dépendances
- ✅ .gitignore configuré pour Python et data science

### 2. **Notebook d'Analyse Exploratoire (EDA)**
Le notebook `01_EDA.ipynb` contient :
- Configuration et imports
- Chargement des données avec gestion d'erreurs
- Analyse complète de la variable cible (TARGET)
- Analyse des valeurs manquantes
- Distributions des variables numériques
- Détection des outliers avec box plots
- Analyse des variables catégorielles
- Analyse bivariée (relation avec TARGET)
- Matrice de corrélation
- Détection de multicolinéarité
- Synthèse et insights

### 3. **Modules Python Professionnels**

#### `data_processing.py`
Classes implémentées :
- **DataLoader** : Chargement des données
- **DataCleaner** : Nettoyage et imputation
- **DataSplitter** : Division train/val/test
- **DataScaler** : Normalisation/standardisation

#### `feature_engineering.py`
Classes implémentées :
- **FinancialFeatures** : Ratios financiers, features d'âge et familiales
- **DocumentFeatures** : Comptage de documents
- **ExternalSourceFeatures** : Agrégations de scores externes
- **TimeFeatures** : Features temporelles
- **PolynomialFeatureCreator** : Features polynomiales
- **FeatureEngineeringPipeline** : Pipeline complet

#### `modeling.py`
Classes implémentées :
- **BaselineModels** : Logistic Regression, Decision Trees
- **EnsembleModels** : Random Forest, Gradient Boosting
- **BoostingModels** : XGBoost, LightGBM, CatBoost
- **NeuralNetworkModels** : MLP Classifier
- **ModelTrainer** : Entraînement et validation croisée
- **ModelSaver** : Sauvegarde/chargement de modèles
- **ModelFactory** : Factory pattern pour créer des modèles

#### `evaluation.py`
Classes implémentées :
- **ModelEvaluator** : Calcul de toutes les métriques
- **ConfusionMatrixPlotter** : Visualisation matrice de confusion
- **ROCCurvePlotter** : Courbes ROC (simple et comparaison)
- **PrecisionRecallPlotter** : Courbes Precision-Recall
- **BusinessMetrics** : Métriques business et coûts
- **ModelComparison** : Comparaison de modèles

#### `visualization.py`
Classes implémentées :
- **DataDistributionPlots** : Distributions numériques et catégorielles
- **CorrelationPlots** : Heatmaps de corrélation
- **FeatureImportancePlots** : Importance des features
- **InteractivePlots** : Visualisations Plotly
- **ReportGenerator** : Rapports visuels automatiques

---

## 🚀 Prochaines Étapes

### Étape 1 : Télécharger les Données
```powershell
# Aller sur Kaggle et télécharger:
# https://www.kaggle.com/c/home-credit-default-risk/data
# Placer application_train.csv dans data/raw/
```

### Étape 2 : Installer l'Environnement
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### Étape 3 : Exécuter le Notebook EDA
```powershell
jupyter notebook notebooks/01_EDA.ipynb
```

### Étape 4 : Créer les Notebooks Suivants
- **02_Preprocessing.ipynb** : Prétraitement et feature engineering
- **03_Modeling.ipynb** : Entraînement et comparaison de modèles
- **04_Optimization.ipynb** : Optimisation et feature selection

---

## 📊 Fonctionnalités Clés Implémentées

### Gestion du Déséquilibre de Classes
- Support pour SMOTE, ADASYN, NearMiss
- Class weights dans les modèles
- Métriques adaptées (ROC-AUC, Precision-Recall)

### Multiples Algorithmes
- Baseline : Logistic Regression, Decision Trees
- Ensembles : Random Forest, Gradient Boosting
- Boosting : XGBoost, LightGBM, CatBoost
- Deep Learning : MLP

### Feature Engineering Avancé
- 20+ features financières dérivées
- Ratios et agrégations
- Features temporelles
- Interactions polynomiales

### Évaluation Complète
- Métriques ML : Accuracy, Precision, Recall, F1, ROC-AUC
- Visualisations : ROC curves, Confusion matrices, PR curves
- Métriques business : Coûts des erreurs

---

## 🎓 Compétences Démontrées

### Data Science
- ✅ Analyse exploratoire approfondie
- ✅ Feature engineering créatif
- ✅ Gestion du déséquilibre de classes
- ✅ Comparaison rigoureuse de modèles

### Software Engineering
- ✅ Code modulaire et réutilisable
- ✅ Documentation complète
- ✅ Bonnes pratiques Python (classes, docstrings)
- ✅ Gestion de projet structurée

### Machine Learning
- ✅ Multiples algorithmes implémentés
- ✅ Validation croisée stratifiée
- ✅ Optimisation d'hyperparamètres
- ✅ Métriques adaptées au problème

### Visualisation
- ✅ Matplotlib/Seaborn pour analyses
- ✅ Plotly pour interactivité
- ✅ Rapports visuels automatiques

---

## 💡 Comment Utiliser le Code

### Exemple 1 : Pipeline Complet Simplifié
```python
from src.data_processing import DataLoader, DataCleaner, DataSplitter
from src.feature_engineering import FeatureEngineeringPipeline
from src.modeling import ModelFactory, ModelTrainer
from src.evaluation import ModelEvaluator, ROCCurvePlotter

# 1. Charger
loader = DataLoader('data/raw')
df = loader.load_application_data()

# 2. Nettoyer
cleaner = DataCleaner()
df = cleaner.handle_missing_values(df)
df = cleaner.encode_categorical(df, method='label')

# 3. Features
df = FeatureEngineeringPipeline.apply_all_transformations(df)

# 4. Split
splitter = DataSplitter()
X_train, X_val, X_test, y_train, y_val, y_test = splitter.split_data(df, 'TARGET')

# 5. Modèle
model = ModelFactory.create_model('xgb', n_estimators=100)
trainer = ModelTrainer()
model = trainer.train_model(model, X_train, y_train)

# 6. Évaluer
y_pred_proba = model.predict_proba(X_test)[:, 1]
evaluator = ModelEvaluator()
metrics = evaluator.calculate_metrics(y_test, (y_pred_proba > 0.5).astype(int), y_pred_proba)
evaluator.print_metrics(metrics, "XGBoost")
```

### Exemple 2 : Comparaison de Modèles
```python
from src.modeling import ModelFactory, ModelTrainer
from src.evaluation import ModelComparison

models = {
    'Logistic': ModelFactory.create_model('logistic'),
    'Random Forest': ModelFactory.create_model('rf'),
    'XGBoost': ModelFactory.create_model('xgb'),
    'LightGBM': ModelFactory.create_model('lgb')
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    metrics = ModelEvaluator.calculate_metrics(y_test, (y_pred_proba > 0.5).astype(int), y_pred_proba)
    results[name] = metrics

comparison_df = ModelComparison.create_comparison_table(results)
print(comparison_df)
```

---

## 📈 Métriques de Succès du Projet

Le projet sera considéré comme réussi si :
- ✅ ROC-AUC > 0.75 sur le test set
- ✅ Recall > 60% pour la classe positive (défaut)
- ✅ Code modulaire et bien documenté
- ✅ Pipeline reproductible et industrialisable
- ✅ Comparaison rigoureuse de ≥5 algorithmes
- ✅ Analyse d'interprétabilité (SHAP)

---

## 🔧 Technologies et Bibliothèques

- **Python 3.x**
- **Data:** pandas, numpy
- **ML:** scikit-learn, xgboost, lightgbm, catboost
- **Imbalanced:** imbalanced-learn
- **Viz:** matplotlib, seaborn, plotly
- **Interpretability:** shap
- **Notebook:** jupyter

---

## 📝 Notes Importantes

1. **Données sensibles** : Les fichiers CSV sont dans .gitignore
2. **Reproductibilité** : RANDOM_STATE=42 partout
3. **Mémoire** : Le dataset complet peut être volumineux (>300k lignes)
4. **Performance** : LightGBM est plus rapide que XGBoost pour les tests

---

## ✨ Points Forts du Projet

1. **Structure professionnelle** : Code organisé en modules réutilisables
2. **Documentation exhaustive** : README, QUICKSTART, docstrings
3. **Flexibilité** : Factory pattern pour créer n'importe quel modèle
4. **Évaluation complète** : Métriques ML + business
5. **Visualisations riches** : 10+ types de graphiques
6. **Best practices** : Validation croisée, stratification, scaling

---

**🎉 Le projet est maintenant prêt à démarrer ! Suivez le QUICKSTART.md pour commencer.**
