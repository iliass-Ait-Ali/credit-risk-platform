# 🚀 Guide de Démarrage Rapide

## Bienvenue dans le Projet de Prédiction du Risque de Crédit !

Ce guide vous aidera à démarrer rapidement avec le projet.

---

## 📋 Étape 1: Installation de l'Environnement

### Option A: Environnement Virtuel Python

```powershell
# Créer un environnement virtuel
python -m venv venv

# Activer l'environnement (Windows)
.\venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

### Option B: Conda

```powershell
# Créer un environnement conda
conda create -n credit_risk python=3.11

# Activer l'environnement
conda activate credit_risk

# Installer les dépendances
pip install -r requirements.txt
```

---

## 📥 Étape 2: Télécharger les Données

### Depuis Kaggle

1. Créer un compte sur [Kaggle](https://www.kaggle.com)
2. Aller sur la compétition: [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data)
3. Télécharger les fichiers suivants :
   - `application_train.csv`
   - `application_test.csv`
   - Optionnel: `bureau.csv`, `previous_application.csv`, etc.

4. Placer les fichiers dans le dossier `data/raw/`

### Vérification

```powershell
# Vérifier que les fichiers sont présents
ls data/raw/
```

---

## 🎯 Étape 3: Lancer l'Analyse Exploratoire

### Ouvrir Jupyter Notebook

```powershell
# Lancer Jupyter
jupyter notebook

# Ou utiliser Jupyter Lab
jupyter lab
```

### Naviguer vers le notebook

1. Ouvrir `notebooks/01_EDA.ipynb`
2. Exécuter les cellules séquentiellement (Shift + Enter)
3. Explorer les visualisations et insights

---

## 🔧 Étape 4: Utiliser les Modules Python

### Exemple d'utilisation

```python
# Importer les modules
from src.data_processing import DataLoader, DataCleaner
from src.feature_engineering import FeatureEngineeringPipeline
from src.modeling import ModelFactory, ModelTrainer
from src.evaluation import ModelEvaluator

# Charger les données
loader = DataLoader('data/raw')
df = loader.load_application_data(train=True)

# Nettoyer les données
cleaner = DataCleaner()
df_clean = cleaner.handle_missing_values(df, strategy='simple')

# Feature engineering
df_engineered = FeatureEngineeringPipeline.apply_all_transformations(df_clean)

# Créer et entraîner un modèle
model = ModelFactory.create_model('xgb')
trainer = ModelTrainer()
model_trained = trainer.train_model(model, X_train, y_train, "XGBoost")

# Évaluer
evaluator = ModelEvaluator()
metrics = evaluator.calculate_metrics(y_test, y_pred, y_pred_proba)
evaluator.print_metrics(metrics, "XGBoost")
```

---

## 📊 Étape 5: Workflow Recommandé

### 1. **Exploration (EDA)**
```
notebooks/01_EDA.ipynb
```
- Comprendre les données
- Identifier les patterns
- Détecter les problèmes (valeurs manquantes, outliers)

### 2. **Prétraitement et Feature Engineering**
```
notebooks/02_Preprocessing.ipynb  (à créer)
```
- Nettoyer les données
- Créer de nouvelles features
- Encoder les variables catégorielles

### 3. **Modélisation**
```
notebooks/03_Modeling.ipynb  (à créer)
```
- Gérer le déséquilibre de classes
- Entraîner plusieurs modèles
- Comparer les performances

### 4. **Optimisation**
```
notebooks/04_Optimization.ipynb  (à créer)
```
- Tuning des hyperparamètres
- Feature selection
- Ensembles de modèles

---

## 🎨 Étape 6: Générer des Visualisations

```python
from src.visualization import DataDistributionPlots, CorrelationPlots
from pathlib import Path

# Définir le chemin de sauvegarde
figures_path = Path('reports/figures')

# Créer des visualisations
plotter = DataDistributionPlots()
fig = plotter.plot_numerical_distribution(df, 'AMT_CREDIT', target_col='TARGET')
plt.savefig(figures_path / 'credit_distribution.png', dpi=300)
```

---

## 🔍 Étape 7: Techniques de Rééchantillonnage

```python
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import NearMiss
from imblearn.combine import SMOTETomek

# SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

# ADASYN
adasyn = ADASYN(random_state=42)
X_resampled, y_resampled = adasyn.fit_resample(X_train, y_train)

# SMOTETomek (hybride)
smotetomek = SMOTETomek(random_state=42)
X_resampled, y_resampled = smotetomek.fit_resample(X_train, y_train)
```

---

## 📈 Étape 8: Métriques d'Évaluation

### Métriques Principales

1. **ROC-AUC** (métrique principale pour ce projet)
2. **Precision-Recall AUC**
3. **F1-Score**
4. **Confusion Matrix**

### Code d'évaluation

```python
from src.evaluation import (
    ModelEvaluator, 
    ROCCurvePlotter, 
    ConfusionMatrixPlotter
)

# Évaluer le modèle
evaluator = ModelEvaluator()
metrics = evaluator.calculate_metrics(y_test, y_pred, y_pred_proba)
evaluator.print_metrics(metrics, "Mon Modèle")

# Visualiser ROC
roc_plotter = ROCCurvePlotter()
roc_plotter.plot_roc_curve(y_test, y_pred_proba, "Mon Modèle", 
                           save_path='reports/figures/roc_curve.png')

# Matrice de confusion
cm_plotter = ConfusionMatrixPlotter()
cm_plotter.plot_confusion_matrix(y_test, y_pred, "Mon Modèle",
                                 save_path='reports/figures/confusion_matrix.png')
```

---

## 💡 Conseils et Bonnes Pratiques

### 1. **Gestion de la Mémoire**
```python
import gc

# Libérer la mémoire après utilisation
del df_large
gc.collect()
```

### 2. **Reproductibilité**
```python
# Toujours fixer le random_state
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
```

### 3. **Sauvegarder les Modèles**
```python
from src.modeling import ModelSaver

saver = ModelSaver()
saver.save_model(model, 'xgboost_v1', 'models/')
```

### 4. **Validation Croisée**
```python
from src.modeling import ModelTrainer

trainer = ModelTrainer()
cv_results = trainer.cross_validate_model(
    model, X, y, cv=5, scoring='roc_auc'
)
```

---

## 🐛 Résolution de Problèmes

### Problème: "FileNotFoundError: application_train.csv"
**Solution:** Télécharger les données depuis Kaggle et les placer dans `data/raw/`

### Problème: "MemoryError"
**Solution:** 
- Utiliser un échantillon des données pour les tests
- Augmenter la RAM disponible
- Utiliser le chunking pour lire les fichiers

### Problème: Modèle trop long à entraîner
**Solution:**
- Réduire n_estimators
- Utiliser un sous-échantillon pour les tests
- Utiliser LightGBM qui est plus rapide que XGBoost

---

## 📚 Ressources Utiles

- **Documentation Scikit-learn:** https://scikit-learn.org/
- **Imbalanced-learn:** https://imbalanced-learn.org/
- **XGBoost:** https://xgboost.readthedocs.io/
- **LightGBM:** https://lightgbm.readthedocs.io/
- **SHAP:** https://shap.readthedocs.io/

---

## 📞 Support

Pour toute question ou problème, consultez:
- La documentation du projet dans `README.md`
- Les commentaires dans les notebooks
- Les docstrings dans les modules `src/`

---

## ✅ Checklist de Démarrage

- [ ] Environnement virtuel créé et activé
- [ ] Dépendances installées (`pip install -r requirements.txt`)
- [ ] Données téléchargées et placées dans `data/raw/`
- [ ] Notebook EDA exécuté avec succès
- [ ] Modules Python testés
- [ ] Première visualisation générée
- [ ] Premier modèle entraîné

---

**Bon courage et bonne analyse ! 🚀📊**
