"""
Module de modélisation pour le projet de crédit risk.

Ce module contient des fonctions pour entraîner et gérer différents
modèles de machine learning.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class BaselineModels:
    """Classe pour les modèles de baseline."""
    
    @staticmethod
    def logistic_regression(class_weight='balanced', random_state=42):
        """
        Créer un modèle de régression logistique.
        
        Args:
            class_weight (str ou dict): Poids des classes
            random_state (int): Seed pour reproductibilité
            
        Returns:
            LogisticRegression: Modèle configuré
        """
        model = LogisticRegression(
            class_weight=class_weight,
            random_state=random_state,
            max_iter=1000,
            solver='lbfgs'
        )
        return model
    
    @staticmethod
    def decision_tree(class_weight='balanced', random_state=42):
        """
        Créer un modèle d'arbre de décision.
        
        Args:
            class_weight (str ou dict): Poids des classes
            random_state (int): Seed pour reproductibilité
            
        Returns:
            DecisionTreeClassifier: Modèle configuré
        """
        model = DecisionTreeClassifier(
            class_weight=class_weight,
            random_state=random_state,
            max_depth=10,
            min_samples_split=100,
            min_samples_leaf=50
        )
        return model


class EnsembleModels:
    """Classe pour les modèles d'ensemble."""
    
    @staticmethod
    def random_forest(n_estimators=100, class_weight='balanced', random_state=42):
        """
        Créer un modèle Random Forest.
        
        Args:
            n_estimators (int): Nombre d'arbres
            class_weight (str ou dict): Poids des classes
            random_state (int): Seed pour reproductibilité
            
        Returns:
            RandomForestClassifier: Modèle configuré
        """
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight=class_weight,
            random_state=random_state,
            max_depth=15,
            min_samples_split=50,
            min_samples_leaf=20,
            n_jobs=-1,
            verbose=0
        )
        return model
    
    @staticmethod
    def gradient_boosting(n_estimators=100, learning_rate=0.1, random_state=42):
        """
        Créer un modèle Gradient Boosting.
        
        Args:
            n_estimators (int): Nombre d'arbres
            learning_rate (float): Taux d'apprentissage
            random_state (int): Seed pour reproductibilité
            
        Returns:
            GradientBoostingClassifier: Modèle configuré
        """
        model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=5,
            min_samples_split=50,
            min_samples_leaf=20,
            random_state=random_state,
            verbose=0
        )
        return model


class BoostingModels:
    """Classe pour les modèles de boosting avancés."""
    
    @staticmethod
    def xgboost(n_estimators=100, learning_rate=0.1, scale_pos_weight=None, random_state=42):
        """
        Créer un modèle XGBoost.
        
        Args:
            n_estimators (int): Nombre d'arbres
            learning_rate (float): Taux d'apprentissage
            scale_pos_weight (float): Ratio pour gérer le déséquilibre
            random_state (int): Seed pour reproductibilité
            
        Returns:
            xgb.XGBClassifier: Modèle configuré
        """
        # Si scale_pos_weight n'est pas fourni, calculer automatiquement
        if scale_pos_weight is None:
            scale_pos_weight = 1
        
        model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=6,
            min_child_weight=1,
            gamma=0,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            use_label_encoder=False,
            eval_metric='logloss',
            n_jobs=-1,
            verbosity=0
        )
        return model
    
    @staticmethod
    def lightgbm(n_estimators=100, learning_rate=0.1, scale_pos_weight=None, random_state=42):
        """
        Créer un modèle LightGBM.
        
        Args:
            n_estimators (int): Nombre d'arbres
            learning_rate (float): Taux d'apprentissage
            scale_pos_weight (float): Ratio pour gérer le déséquilibre
            random_state (int): Seed pour reproductibilité
            
        Returns:
            lgb.LGBMClassifier: Modèle configuré
        """
        if scale_pos_weight is None:
            scale_pos_weight = 1
        
        model = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=6,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1
        )
        return model
    
    @staticmethod
    def catboost(n_estimators=100, learning_rate=0.1, scale_pos_weight=None, random_state=42):
        """
        Créer un modèle CatBoost.
        
        Args:
            n_estimators (int): Nombre d'arbres
            learning_rate (float): Taux d'apprentissage
            scale_pos_weight (float): Ratio pour gérer le déséquilibre
            random_state (int): Seed pour reproductibilité
            
        Returns:
            cb.CatBoostClassifier: Modèle configuré
        """
        if scale_pos_weight is None:
            scale_pos_weight = 1
        
        model = cb.CatBoostClassifier(
            iterations=n_estimators,
            learning_rate=learning_rate,
            depth=6,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            verbose=False,
            thread_count=-1
        )
        return model


class NeuralNetworkModels:
    """Classe pour les modèles de réseaux de neurones."""
    
    @staticmethod
    def mlp_classifier(hidden_layers=(100, 50), learning_rate=0.001, random_state=42):
        """
        Créer un modèle MLP (Multi-Layer Perceptron).
        
        Args:
            hidden_layers (tuple): Taille des couches cachées
            learning_rate (float): Taux d'apprentissage
            random_state (int): Seed pour reproductibilité
            
        Returns:
            MLPClassifier: Modèle configuré
        """
        model = MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            activation='relu',
            solver='adam',
            alpha=0.0001,
            batch_size='auto',
            learning_rate_init=learning_rate,
            max_iter=500,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.1,
            verbose=False
        )
        return model


class ModelTrainer:
    """Classe pour entraîner et évaluer les modèles."""
    
    @staticmethod
    def train_model(model, X_train, y_train, model_name="Model"):
        """
        Entraîner un modèle.
        
        Args:
            model: Modèle sklearn/xgboost/lightgbm/catboost
            X_train: Features d'entraînement
            y_train: Target d'entraînement
            model_name (str): Nom du modèle pour affichage
            
        Returns:
            model: Modèle entraîné
        """
        print(f"🔄 Entraînement de {model_name}...")
        model.fit(X_train, y_train)
        print(f"✅ {model_name} entraîné!")
        return model
    
    @staticmethod
    def cross_validate_model(model, X, y, cv=5, scoring='roc_auc', model_name="Model"):
        """
        Effectuer une validation croisée stratifiée.
        
        Args:
            model: Modèle à évaluer
            X: Features
            y: Target
            cv (int): Nombre de folds
            scoring (str): Métrique d'évaluation
            model_name (str): Nom du modèle
            
        Returns:
            dict: Résultats de la CV
        """
        print(f"🔄 Validation croisée de {model_name} ({cv} folds)...")
        
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        
        scores = cross_val_score(
            model, X, y,
            cv=skf,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )
        
        results = {
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'all_scores': scores
        }
        
        print(f"✅ {model_name}: {scoring.upper()} = {results['mean_score']:.4f} (+/- {results['std_score']:.4f})")
        
        return results


class ModelSaver:
    """Classe pour sauvegarder et charger les modèles."""
    
    @staticmethod
    def save_model(model, model_name, save_path):
        """
        Sauvegarder un modèle entraîné.
        
        Args:
            model: Modèle à sauvegarder
            model_name (str): Nom du modèle
            save_path (str ou Path): Chemin de sauvegarde
            
        Returns:
            str: Chemin complet du fichier sauvegardé
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        filepath = save_path / f"{model_name}.pkl"
        joblib.dump(model, filepath)
        
        print(f"💾 Modèle sauvegardé: {filepath}")
        
        return str(filepath)
    
    @staticmethod
    def load_model(filepath):
        """
        Charger un modèle sauvegardé.
        
        Args:
            filepath (str ou Path): Chemin du fichier
            
        Returns:
            model: Modèle chargé
        """
        model = joblib.load(filepath)
        print(f"📂 Modèle chargé: {filepath}")
        return model


class ModelFactory:
    """Factory pour créer différents types de modèles facilement."""
    
    @staticmethod
    def create_model(model_type, **kwargs):
        """
        Créer un modèle selon le type spécifié.
        
        Args:
            model_type (str): Type de modèle ('logistic', 'rf', 'xgb', 'lgb', 'cb', 'mlp')
            **kwargs: Arguments spécifiques au modèle
            
        Returns:
            model: Modèle configuré
        """
        models = {
            'logistic': BaselineModels.logistic_regression,
            'decision_tree': BaselineModels.decision_tree,
            'rf': EnsembleModels.random_forest,
            'gb': EnsembleModels.gradient_boosting,
            'xgb': BoostingModels.xgboost,
            'lgb': BoostingModels.lightgbm,
            'catboost': BoostingModels.catboost,
            'mlp': NeuralNetworkModels.mlp_classifier
        }
        
        if model_type not in models:
            raise ValueError(f"Type de modèle inconnu: {model_type}. Disponibles: {list(models.keys())}")
        
        return models[model_type](**kwargs)


if __name__ == "__main__":
    # Exemple d'utilisation
    print("Module modeling.py")
    print("Fonctionnalités: BaselineModels, EnsembleModels, BoostingModels, NeuralNetworkModels")
    print("Modèles disponibles: logistic, decision_tree, rf, gb, xgb, lgb, catboost, mlp")
