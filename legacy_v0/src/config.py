"""
Configuration du Projet de Prédiction du Risque de Défaut de Crédit
====================================================================

Ce fichier contient toutes les configurations centralisées du projet.
"""

from pathlib import Path
import os

# ==============================================================================
# CHEMINS DU PROJET
# ==============================================================================

# Chemin racine du projet
BASE_PATH = Path(__file__).parent

# Chemins des données
DATA_PATH = BASE_PATH / 'data'
RAW_DATA_PATH = DATA_PATH / 'raw'
PROCESSED_DATA_PATH = DATA_PATH / 'processed'
FEATURES_PATH = DATA_PATH / 'features'

# Chemins des modèles et rapports
MODELS_PATH = BASE_PATH / 'models'
REPORTS_PATH = BASE_PATH / 'reports'
FIGURES_PATH = REPORTS_PATH / 'figures'
RESULTS_PATH = REPORTS_PATH / 'results'

# ==============================================================================
# CONFIGURATION DES DONNÉES
# ==============================================================================

# Noms des fichiers de données
RAW_DATA_FILES = {
    'application_train': 'application_train.csv',
    'application_test': 'application_test.csv',
    'bureau': 'bureau.csv',
    'bureau_balance': 'bureau_balance.csv',
    'credit_card_balance': 'credit_card_balance.csv',
    'installments_payments': 'installments_payments.csv',
    'POS_CASH_balance': 'POS_CASH_balance.csv',
    'previous_application': 'previous_application.csv'
}

# Seuils de traitement des données
MISSING_THRESHOLD = 60  # % de valeurs manquantes pour supprimer une colonne
OUTLIER_THRESHOLD = 3   # Écart-types pour détecter les outliers
CARDINALITY_THRESHOLD = 10  # Seuil pour choisir entre OHE et Label Encoding

# Variable cible
TARGET_COLUMN = 'TARGET'
ID_COLUMN = 'SK_ID_CURR'

# ==============================================================================
# CONFIGURATION DES MODÈLES
# ==============================================================================

# Graine aléatoire pour la reproductibilité
RANDOM_STATE = 42

# Proportions de séparation des données
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Hyperparamètres par défaut des modèles
MODEL_PARAMS = {
    'logistic_regression': {
        'max_iter': 1000,
        'class_weight': 'balanced',
        'solver': 'lbfgs'
    },
    'decision_tree': {
        'max_depth': 10,
        'min_samples_split': 20,
        'min_samples_leaf': 10,
        'class_weight': 'balanced'
    },
    'random_forest': {
        'n_estimators': 200,
        'max_depth': 15,
        'min_samples_split': 10,
        'min_samples_leaf': 5,
        'class_weight': 'balanced',
        'n_jobs': -1
    },
    'xgboost': {
        'n_estimators': 300,
        'max_depth': 6,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'eval_metric': 'auc',
        'verbosity': 0
    },
    'lightgbm': {
        'n_estimators': 300,
        'max_depth': 6,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'class_weight': 'balanced',
        'verbose': -1
    },
    'catboost': {
        'iterations': 300,
        'depth': 6,
        'learning_rate': 0.05,
        'auto_class_weights': 'Balanced',
        'verbose': 0
    }
}

# Espace de recherche pour l'optimisation
HYPERPARAMETER_GRID = {
    'n_estimators': [200, 300, 400, 500],
    'max_depth': [4, 6, 8, 10],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9],
    'min_child_samples': [20, 50, 100],
    'reg_alpha': [0, 0.1, 1],
    'reg_lambda': [0, 0.1, 1]
}

# ==============================================================================
# CONFIGURATION DE L'ÉVALUATION
# ==============================================================================

# Métriques principales
PRIMARY_METRIC = 'roc_auc'  # Métrique principale pour la sélection
METRICS = ['roc_auc', 'average_precision', 'accuracy', 'precision', 'recall', 'f1']

# Configuration de la validation croisée
CV_FOLDS = 5
CV_SHUFFLE = True

# Seuils de classification
DEFAULT_THRESHOLD = 0.5
BUSINESS_THRESHOLDS = {
    'conservative': 0.3,  # Plus de faux positifs, moins de faux négatifs
    'balanced': 0.5,      # Équilibré
    'aggressive': 0.7     # Moins de faux positifs, plus de faux négatifs
}

# ==============================================================================
# CONFIGURATION DES VISUALISATIONS
# ==============================================================================

# Style de visualisation
PLOT_STYLE = 'seaborn'
FIGURE_SIZE = (12, 8)
DPI = 150

# Palette de couleurs
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'success': '#28A745',
    'danger': '#DC3545',
    'warning': '#FFC107',
    'info': '#17A2B8'
}

# ==============================================================================
# CONFIGURATION SHAP
# ==============================================================================

SHAP_SAMPLE_SIZE = 1000  # Nombre d'observations pour le calcul SHAP
SHAP_MAX_DISPLAY = 20    # Nombre de features à afficher

# ==============================================================================
# FONCTIONS UTILITAIRES
# ==============================================================================

def create_directories():
    """Crée tous les répertoires nécessaires au projet"""
    directories = [
        RAW_DATA_PATH,
        PROCESSED_DATA_PATH,
        FEATURES_PATH,
        MODELS_PATH,
        FIGURES_PATH,
        RESULTS_PATH
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    print("✅ Répertoires créés")

def get_data_path(data_name):
    """Retourne le chemin complet d'un fichier de données"""
    if data_name in RAW_DATA_FILES:
        return RAW_DATA_PATH / RAW_DATA_FILES[data_name]
    return None

def get_model_path(model_name):
    """Retourne le chemin pour sauvegarder un modèle"""
    return MODELS_PATH / f'{model_name}.joblib'

def print_config():
    """Affiche la configuration actuelle"""
    print("=" * 60)
    print("📋 CONFIGURATION DU PROJET")
    print("=" * 60)
    print(f"\n📁 CHEMINS:")
    print(f"   BASE_PATH: {BASE_PATH}")
    print(f"   DATA_PATH: {DATA_PATH}")
    print(f"   MODELS_PATH: {MODELS_PATH}")
    
    print(f"\n📊 DONNÉES:")
    print(f"   Missing Threshold: {MISSING_THRESHOLD}%")
    print(f"   Cardinality Threshold: {CARDINALITY_THRESHOLD}")
    print(f"   Train/Val/Test: {TRAIN_SIZE}/{VAL_SIZE}/{TEST_SIZE}")
    
    print(f"\n🔧 MODÈLES:")
    print(f"   Random State: {RANDOM_STATE}")
    print(f"   Primary Metric: {PRIMARY_METRIC}")
    print(f"   CV Folds: {CV_FOLDS}")
    
    print("=" * 60)


if __name__ == "__main__":
    create_directories()
    print_config()
