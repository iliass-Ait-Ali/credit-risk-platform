"""
Module de traitement et préparation des données.

Ce module contient des fonctions pour charger, nettoyer et transformer
les données du projet Home Credit Default Risk.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
import warnings
warnings.filterwarnings('ignore')


class DataLoader:
    """Classe pour charger les données depuis différentes sources."""
    
    def __init__(self, data_path):
        """
        Initialiser le DataLoader.
        
        Args:
            data_path (str ou Path): Chemin vers le dossier des données
        """
        self.data_path = Path(data_path)
    
    def load_application_data(self, train=True):
        """
        Charger les données d'application (train ou test).
        
        Args:
            train (bool): Si True, charge application_train.csv, sinon application_test.csv
            
        Returns:
            pd.DataFrame: DataFrame des données chargées
        """
        filename = 'application_train.csv' if train else 'application_test.csv'
        filepath = self.data_path / filename
        
        try:
            df = pd.read_csv(filepath)
            print(f"✅ Données chargées: {filename}")
            print(f"   Dimensions: {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
            return df
        except FileNotFoundError:
            print(f"❌ Fichier non trouvé: {filepath}")
            return None
    
    def load_bureau_data(self):
        """Charger les données du bureau de crédit."""
        filepath = self.data_path / 'bureau.csv'
        try:
            df = pd.read_csv(filepath)
            print(f"✅ Bureau data chargée: {df.shape}")
            return df
        except FileNotFoundError:
            print(f"⚠️  Fichier bureau.csv non trouvé")
            return None


class DataCleaner:
    """Classe pour nettoyer et préparer les données."""
    
    @staticmethod
    def handle_missing_values(df, strategy='simple', threshold=0.5):
        """
        Gérer les valeurs manquantes.
        
        Args:
            df (pd.DataFrame): DataFrame à traiter
            strategy (str): 'simple', 'drop', ou 'median'
            threshold (float): Seuil pour supprimer les colonnes (% de missing)
            
        Returns:
            pd.DataFrame: DataFrame traité
        """
        df_clean = df.copy()
        
        if strategy == 'drop':
            # Supprimer les colonnes avec trop de valeurs manquantes
            missing_pct = df_clean.isnull().sum() / len(df_clean)
            cols_to_drop = missing_pct[missing_pct > threshold].index
            df_clean = df_clean.drop(columns=cols_to_drop)
            print(f"🗑️  Suppression de {len(cols_to_drop)} colonnes (>{threshold*100}% missing)")
        
        elif strategy == 'simple':
            # Imputation simple: médiane pour numériques, mode pour catégorielles
            for col in df_clean.columns:
                if df_clean[col].isnull().any():
                    if df_clean[col].dtype in ['float64', 'int64']:
                        df_clean[col].fillna(df_clean[col].median(), inplace=True)
                    else:
                        df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
            print("✅ Imputation simple effectuée")
        
        elif strategy == 'median':
            # Imputation par médiane pour toutes les colonnes numériques
            numerical_cols = df_clean.select_dtypes(include=['float64', 'int64']).columns
            for col in numerical_cols:
                if df_clean[col].isnull().any():
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
            print("✅ Imputation par médiane effectuée")
        
        return df_clean
    
    @staticmethod
    def encode_categorical(df, method='label', target_col=None):
        """
        Encoder les variables catégorielles.
        
        Args:
            df (pd.DataFrame): DataFrame à traiter
            method (str): 'label', 'onehot', ou 'target'
            target_col (str): Nom de la colonne cible (pour target encoding)
            
        Returns:
            pd.DataFrame: DataFrame avec variables encodées
        """
        df_encoded = df.copy()
        categorical_cols = df_encoded.select_dtypes(include=['object']).columns.tolist()
        
        if method == 'label':
            # Label Encoding
            label_encoders = {}
            for col in categorical_cols:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                label_encoders[col] = le
            print(f"✅ Label encoding effectué sur {len(categorical_cols)} colonnes")
        
        elif method == 'onehot':
            # One-Hot Encoding
            df_encoded = pd.get_dummies(df_encoded, columns=categorical_cols, drop_first=True)
            print(f"✅ One-hot encoding effectué")
        
        elif method == 'target' and target_col:
            # Target Encoding (moyenne de la cible par catégorie)
            for col in categorical_cols:
                if col != target_col:
                    target_mean = df_encoded.groupby(col)[target_col].mean()
                    df_encoded[col + '_target_enc'] = df_encoded[col].map(target_mean)
                    df_encoded.drop(col, axis=1, inplace=True)
            print(f"✅ Target encoding effectué sur {len(categorical_cols)} colonnes")
        
        return df_encoded
    
    @staticmethod
    def remove_outliers(df, columns, method='iqr', threshold=1.5):
        """
        Supprimer ou traiter les outliers.
        
        Args:
            df (pd.DataFrame): DataFrame à traiter
            columns (list): Liste des colonnes à traiter
            method (str): 'iqr' ou 'zscore'
            threshold (float): Seuil pour IQR (défaut 1.5) ou Z-score (défaut 3)
            
        Returns:
            pd.DataFrame: DataFrame sans outliers
        """
        df_clean = df.copy()
        
        for col in columns:
            if col not in df_clean.columns:
                continue
                
            if method == 'iqr':
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
                # Winsorization (cap les valeurs extrêmes)
                df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
            
            elif method == 'zscore':
                mean = df_clean[col].mean()
                std = df_clean[col].std()
                df_clean = df_clean[(np.abs((df_clean[col] - mean) / std) <= threshold)]
        
        print(f"✅ Traitement des outliers effectué ({method})")
        return df_clean


class DataSplitter:
    """Classe pour diviser les données en ensembles train/val/test."""
    
    @staticmethod
    def split_data(df, target_col, test_size=0.2, val_size=0.2, random_state=42):
        """
        Diviser les données en train, validation et test.
        
        Args:
            df (pd.DataFrame): DataFrame complet
            target_col (str): Nom de la colonne cible
            test_size (float): Proportion du test set
            val_size (float): Proportion du validation set (du train restant)
            random_state (int): Seed pour reproductibilité
            
        Returns:
            tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Séparer features et target
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Split train+val / test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Split train / val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            random_state=random_state, stratify=y_temp
        )
        
        print("✅ Division des données:")
        print(f"   Train: {X_train.shape[0]:,} ({X_train.shape[0]/len(df)*100:.1f}%)")
        print(f"   Val:   {X_val.shape[0]:,} ({X_val.shape[0]/len(df)*100:.1f}%)")
        print(f"   Test:  {X_test.shape[0]:,} ({X_test.shape[0]/len(df)*100:.1f}%)")
        
        return X_train, X_val, X_test, y_train, y_val, y_test


class DataScaler:
    """Classe pour normaliser/standardiser les données."""
    
    @staticmethod
    def scale_features(X_train, X_val, X_test, method='standard'):
        """
        Normaliser ou standardiser les features.
        
        Args:
            X_train, X_val, X_test: DataFrames à scaler
            method (str): 'standard' ou 'robust'
            
        Returns:
            tuple: (X_train_scaled, X_val_scaled, X_test_scaled, scaler)
        """
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            raise ValueError("method doit être 'standard' ou 'robust'")
        
        # Fit sur train, transform sur tous
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        
        X_val_scaled = pd.DataFrame(
            scaler.transform(X_val),
            columns=X_val.columns,
            index=X_val.index
        )
        
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        
        print(f"✅ Scaling effectué ({method})")
        
        return X_train_scaled, X_val_scaled, X_test_scaled, scaler


# Fonction utilitaire
def get_feature_types(df):
    """
    Identifier les types de features dans un DataFrame.
    
    Args:
        df (pd.DataFrame): DataFrame à analyser
        
    Returns:
        dict: Dictionnaire avec 'numerical' et 'categorical'
    """
    numerical = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical = df.select_dtypes(include=['object']).columns.tolist()
    
    return {
        'numerical': numerical,
        'categorical': categorical
    }


if __name__ == "__main__":
    # Exemple d'utilisation
    print("Module data_processing.py")
    print("Fonctionnalités: DataLoader, DataCleaner, DataSplitter, DataScaler")
