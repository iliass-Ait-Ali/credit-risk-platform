"""
Module de feature engineering pour le projet de crédit risk.

Ce module contient des fonctions pour créer de nouvelles features
à partir des données existantes.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
import warnings
warnings.filterwarnings('ignore')


class FinancialFeatures:
    """Classe pour créer des features financières dérivées."""
    
    @staticmethod
    def create_ratios(df):
        """
        Créer des ratios financiers pertinents.
        
        Args:
            df (pd.DataFrame): DataFrame avec les données
            
        Returns:
            pd.DataFrame: DataFrame avec les nouvelles features
        """
        df_new = df.copy()
        
        # Ratio Dette/Revenu (DTI - Debt to Income)
        if 'AMT_CREDIT' in df.columns and 'AMT_INCOME_TOTAL' in df.columns:
            df_new['CREDIT_INCOME_RATIO'] = df_new['AMT_CREDIT'] / (df_new['AMT_INCOME_TOTAL'] + 1)
            print("✅ CREDIT_INCOME_RATIO créé")
        
        # Ratio Annuité/Revenu
        if 'AMT_ANNUITY' in df.columns and 'AMT_INCOME_TOTAL' in df.columns:
            df_new['ANNUITY_INCOME_RATIO'] = df_new['AMT_ANNUITY'] / (df_new['AMT_INCOME_TOTAL'] + 1)
            print("✅ ANNUITY_INCOME_RATIO créé")
        
        # Ratio Annuité/Crédit (taux d'intérêt implicite)
        if 'AMT_ANNUITY' in df.columns and 'AMT_CREDIT' in df.columns:
            df_new['ANNUITY_CREDIT_RATIO'] = df_new['AMT_ANNUITY'] / (df_new['AMT_CREDIT'] + 1)
            print("✅ ANNUITY_CREDIT_RATIO créé")
        
        # Ratio Prix du bien/Crédit (contribution personnelle)
        if 'AMT_GOODS_PRICE' in df.columns and 'AMT_CREDIT' in df.columns:
            df_new['GOODS_CREDIT_RATIO'] = df_new['AMT_GOODS_PRICE'] / (df_new['AMT_CREDIT'] + 1)
            df_new['DOWN_PAYMENT'] = df_new['AMT_CREDIT'] - df_new['AMT_GOODS_PRICE']
            print("✅ GOODS_CREDIT_RATIO et DOWN_PAYMENT créés")
        
        # Durée du crédit (estimée)
        if 'AMT_CREDIT' in df.columns and 'AMT_ANNUITY' in df.columns:
            df_new['CREDIT_DURATION_YEARS'] = df_new['AMT_CREDIT'] / (df_new['AMT_ANNUITY'] * 12 + 1)
            print("✅ CREDIT_DURATION_YEARS créé")
        
        return df_new
    
    @staticmethod
    def create_age_features(df):
        """
        Créer des features liées à l'âge.
        
        Args:
            df (pd.DataFrame): DataFrame avec les données
            
        Returns:
            pd.DataFrame: DataFrame avec les nouvelles features
        """
        df_new = df.copy()
        
        # Convertir DAYS_BIRTH en années (valeur négative dans le dataset)
        if 'DAYS_BIRTH' in df.columns:
            df_new['AGE_YEARS'] = -df_new['DAYS_BIRTH'] / 365
            df_new['AGE_GROUP'] = pd.cut(df_new['AGE_YEARS'], 
                                         bins=[0, 25, 35, 45, 55, 65, 100],
                                         labels=['<25', '25-35', '35-45', '45-55', '55-65', '65+'])
            print("✅ AGE_YEARS et AGE_GROUP créés")
        
        # Âge au moment de l'emploi
        if 'DAYS_EMPLOYED' in df.columns and 'DAYS_BIRTH' in df.columns:
            df_new['EMPLOYMENT_START_AGE'] = (-df_new['DAYS_BIRTH'] + df_new['DAYS_EMPLOYED']) / 365
            print("✅ EMPLOYMENT_START_AGE créé")
        
        # Durée d'emploi en années
        if 'DAYS_EMPLOYED' in df.columns:
            # Gérer les valeurs aberrantes (365243 = unemployed/retired)
            df_new['EMPLOYMENT_YEARS'] = -df_new['DAYS_EMPLOYED'] / 365
            df_new.loc[df_new['EMPLOYMENT_YEARS'] > 100, 'EMPLOYMENT_YEARS'] = np.nan
            print("✅ EMPLOYMENT_YEARS créé")
        
        # Âge à la fin du crédit
        if 'AGE_YEARS' in df_new.columns and 'CREDIT_DURATION_YEARS' in df_new.columns:
            df_new['AGE_AT_CREDIT_END'] = df_new['AGE_YEARS'] + df_new['CREDIT_DURATION_YEARS']
            print("✅ AGE_AT_CREDIT_END créé")
        
        return df_new
    
    @staticmethod
    def create_family_features(df):
        """
        Créer des features liées à la situation familiale.
        
        Args:
            df (pd.DataFrame): DataFrame avec les données
            
        Returns:
            pd.DataFrame: DataFrame avec les nouvelles features
        """
        df_new = df.copy()
        
        # Revenu par membre de la famille
        if 'AMT_INCOME_TOTAL' in df.columns and 'CNT_FAM_MEMBERS' in df.columns:
            df_new['INCOME_PER_FAMILY_MEMBER'] = df_new['AMT_INCOME_TOTAL'] / (df_new['CNT_FAM_MEMBERS'] + 1)
            print("✅ INCOME_PER_FAMILY_MEMBER créé")
        
        # Nombre d'enfants ratio
        if 'CNT_CHILDREN' in df.columns and 'CNT_FAM_MEMBERS' in df.columns:
            df_new['CHILDREN_RATIO'] = df_new['CNT_CHILDREN'] / (df_new['CNT_FAM_MEMBERS'] + 1)
            print("✅ CHILDREN_RATIO créé")
        
        # Charge familiale (crédit par membre)
        if 'AMT_CREDIT' in df.columns and 'CNT_FAM_MEMBERS' in df.columns:
            df_new['CREDIT_PER_FAMILY_MEMBER'] = df_new['AMT_CREDIT'] / (df_new['CNT_FAM_MEMBERS'] + 1)
            print("✅ CREDIT_PER_FAMILY_MEMBER créé")
        
        return df_new


class DocumentFeatures:
    """Classe pour créer des features basées sur les documents."""
    
    @staticmethod
    def create_document_count(df):
        """
        Compter le nombre total de documents fournis.
        
        Args:
            df (pd.DataFrame): DataFrame avec les données
            
        Returns:
            pd.DataFrame: DataFrame avec les nouvelles features
        """
        df_new = df.copy()
        
        # Identifier les colonnes de documents (FLAG_DOCUMENT_*)
        doc_cols = [col for col in df.columns if col.startswith('FLAG_DOCUMENT')]
        
        if doc_cols:
            df_new['DOCUMENT_COUNT'] = df_new[doc_cols].sum(axis=1)
            print(f"✅ DOCUMENT_COUNT créé ({len(doc_cols)} documents)")
        
        return df_new


class ExternalSourceFeatures:
    """Classe pour créer des features à partir des sources externes."""
    
    @staticmethod
    def create_external_source_features(df):
        """
        Créer des features à partir des scores externes (EXT_SOURCE_X).
        
        Args:
            df (pd.DataFrame): DataFrame avec les données
            
        Returns:
            pd.DataFrame: DataFrame avec les nouvelles features
        """
        df_new = df.copy()
        
        ext_source_cols = [col for col in df.columns if col.startswith('EXT_SOURCE')]
        
        if len(ext_source_cols) > 0:
            # Moyenne des scores externes
            df_new['EXT_SOURCE_MEAN'] = df_new[ext_source_cols].mean(axis=1)
            
            # Min et Max des scores externes
            df_new['EXT_SOURCE_MIN'] = df_new[ext_source_cols].min(axis=1)
            df_new['EXT_SOURCE_MAX'] = df_new[ext_source_cols].max(axis=1)
            
            # Écart-type (variance)
            df_new['EXT_SOURCE_STD'] = df_new[ext_source_cols].std(axis=1)
            
            # Produit des scores (interaction)
            if len(ext_source_cols) >= 2:
                df_new['EXT_SOURCE_PRODUCT'] = df_new[ext_source_cols].prod(axis=1)
            
            print(f"✅ Features EXT_SOURCE créées (mean, min, max, std, product)")
        
        return df_new


class TimeFeatures:
    """Classe pour créer des features temporelles."""
    
    @staticmethod
    def create_time_since_features(df):
        """
        Créer des features 'temps depuis' pour diverses dates.
        
        Args:
            df (pd.DataFrame): DataFrame avec les données
            
        Returns:
            pd.DataFrame: DataFrame avec les nouvelles features
        """
        df_new = df.copy()
        
        # Temps depuis le dernier changement de téléphone
        if 'DAYS_LAST_PHONE_CHANGE' in df.columns:
            df_new['YEARS_LAST_PHONE_CHANGE'] = -df_new['DAYS_LAST_PHONE_CHANGE'] / 365
            print("✅ YEARS_LAST_PHONE_CHANGE créé")
        
        # Temps depuis l'enregistrement
        if 'DAYS_REGISTRATION' in df.columns:
            df_new['YEARS_REGISTRATION'] = -df_new['DAYS_REGISTRATION'] / 365
            print("✅ YEARS_REGISTRATION créé")
        
        # Temps depuis le changement d'identité
        if 'DAYS_ID_PUBLISH' in df.columns:
            df_new['YEARS_ID_PUBLISH'] = -df_new['DAYS_ID_PUBLISH'] / 365
            print("✅ YEARS_ID_PUBLISH créé")
        
        return df_new


class PolynomialFeatureCreator:
    """Classe pour créer des features polynomiales et d'interaction."""
    
    @staticmethod
    def create_polynomial_features(df, feature_list, degree=2, interaction_only=True):
        """
        Créer des features polynomiales pour une liste de features.
        
        Args:
            df (pd.DataFrame): DataFrame avec les données
            feature_list (list): Liste des features à transformer
            degree (int): Degré du polynôme
            interaction_only (bool): Si True, seulement les interactions (pas x^2)
            
        Returns:
            pd.DataFrame: DataFrame avec les nouvelles features
        """
        df_new = df.copy()
        
        # Vérifier que les features existent
        feature_list = [f for f in feature_list if f in df.columns]
        
        if len(feature_list) < 2:
            print("⚠️  Pas assez de features pour créer des polynômes")
            return df_new
        
        poly = PolynomialFeatures(degree=degree, interaction_only=interaction_only, 
                                  include_bias=False)
        
        # Créer les features polynomiales
        poly_features = poly.fit_transform(df[feature_list])
        
        # Obtenir les noms des features
        feature_names = poly.get_feature_names_out(feature_list)
        
        # Ajouter seulement les nouvelles features (exclure les originales)
        new_features = feature_names[len(feature_list):]
        poly_df = pd.DataFrame(
            poly_features[:, len(feature_list):],
            columns=new_features,
            index=df.index
        )
        
        df_new = pd.concat([df_new, poly_df], axis=1)
        
        print(f"✅ {len(new_features)} features polynomiales créées (degree={degree})")
        
        return df_new


class FeatureEngineeringPipeline:
    """Pipeline complet de feature engineering."""
    
    @staticmethod
    def apply_all_transformations(df, verbose=True):
        """
        Appliquer toutes les transformations de feature engineering.
        
        Args:
            df (pd.DataFrame): DataFrame avec les données originales
            verbose (bool): Si True, afficher les messages
            
        Returns:
            pd.DataFrame: DataFrame avec toutes les nouvelles features
        """
        if verbose:
            print("=" * 80)
            print("FEATURE ENGINEERING - Application de toutes les transformations")
            print("=" * 80)
            print(f"\n📊 Dimensions initiales: {df.shape}")
        
        df_engineered = df.copy()
        
        # 1. Features financières
        if verbose:
            print("\n🔹 Création des features financières...")
        df_engineered = FinancialFeatures.create_ratios(df_engineered)
        
        # 2. Features d'âge
        if verbose:
            print("\n🔹 Création des features d'âge...")
        df_engineered = FinancialFeatures.create_age_features(df_engineered)
        
        # 3. Features familiales
        if verbose:
            print("\n🔹 Création des features familiales...")
        df_engineered = FinancialFeatures.create_family_features(df_engineered)
        
        # 4. Features de documents
        if verbose:
            print("\n🔹 Création des features de documents...")
        df_engineered = DocumentFeatures.create_document_count(df_engineered)
        
        # 5. Features de sources externes
        if verbose:
            print("\n🔹 Création des features de sources externes...")
        df_engineered = ExternalSourceFeatures.create_external_source_features(df_engineered)
        
        # 6. Features temporelles
        if verbose:
            print("\n🔹 Création des features temporelles...")
        df_engineered = TimeFeatures.create_time_since_features(df_engineered)
        
        if verbose:
            print(f"\n📊 Dimensions finales: {df_engineered.shape}")
            print(f"✅ {df_engineered.shape[1] - df.shape[1]} nouvelles features créées!")
        
        return df_engineered


if __name__ == "__main__":
    # Exemple d'utilisation
    print("Module feature_engineering.py")
    print("Fonctionnalités: FinancialFeatures, DocumentFeatures, ExternalSourceFeatures, etc.")
