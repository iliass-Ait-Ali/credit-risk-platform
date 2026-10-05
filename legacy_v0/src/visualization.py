"""
Module de visualisation pour le projet de crédit risk.

Ce module contient des fonctions pour créer diverses visualisations
pour l'analyse exploratoire et les résultats.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')


class DataDistributionPlots:
    """Classe pour visualiser les distributions de données."""
    
    @staticmethod
    def plot_numerical_distribution(df, column, target_col=None, bins=50, figsize=(12, 5)):
        """
        Tracer la distribution d'une variable numérique.
        
        Args:
            df (pd.DataFrame): DataFrame
            column (str): Nom de la colonne
            target_col (str): Colonne cible pour stratification
            bins (int): Nombre de bins pour l'histogramme
            figsize (tuple): Taille de la figure
            
        Returns:
            matplotlib.figure.Figure: Figure créée
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Histogramme
        if target_col:
            for target_val in df[target_col].unique():
                subset = df[df[target_col] == target_val][column].dropna()
                axes[0].hist(subset, bins=bins, alpha=0.6, label=f'Target={target_val}')
            axes[0].legend()
        else:
            axes[0].hist(df[column].dropna(), bins=bins, color='#3498db', edgecolor='black')
        
        axes[0].set_xlabel(column, fontweight='bold')
        axes[0].set_ylabel('Fréquence', fontweight='bold')
        axes[0].set_title(f'Distribution de {column}', fontweight='bold')
        axes[0].grid(alpha=0.3)
        
        # Box plot
        if target_col:
            df.boxplot(column=column, by=target_col, ax=axes[1])
            axes[1].set_title(f'Box Plot de {column} par {target_col}', fontweight='bold')
        else:
            axes[1].boxplot(df[column].dropna())
            axes[1].set_title(f'Box Plot de {column}', fontweight='bold')
        
        axes[1].set_ylabel(column, fontweight='bold')
        axes[1].grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_categorical_distribution(df, column, target_col=None, top_n=10, figsize=(12, 6)):
        """
        Tracer la distribution d'une variable catégorielle.
        
        Args:
            df (pd.DataFrame): DataFrame
            column (str): Nom de la colonne
            target_col (str): Colonne cible
            top_n (int): Nombre de catégories à afficher
            figsize (tuple): Taille de la figure
            
        Returns:
            matplotlib.figure.Figure: Figure créée
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        if target_col:
            # Crosstab pour voir la distribution par target
            ct = pd.crosstab(df[column], df[target_col], normalize='index') * 100
            ct_counts = df[column].value_counts().head(top_n)
            ct = ct.loc[ct_counts.index]
            
            ct.plot(kind='barh', stacked=False, ax=ax, color=['#2ecc71', '#e74c3c'])
            ax.set_xlabel('Pourcentage (%)', fontweight='bold')
            ax.legend(title=target_col)
        else:
            value_counts = df[column].value_counts().head(top_n)
            ax.barh(range(len(value_counts)), value_counts.values, color='#9b59b6')
            ax.set_yticks(range(len(value_counts)))
            ax.set_yticklabels(value_counts.index)
            ax.set_xlabel('Count', fontweight='bold')
        
        ax.set_ylabel(column, fontweight='bold')
        ax.set_title(f'Distribution de {column} (Top {top_n})', fontweight='bold', fontsize=14)
        ax.grid(alpha=0.3, axis='x')
        
        plt.tight_layout()
        return fig


class CorrelationPlots:
    """Classe pour visualiser les corrélations."""
    
    @staticmethod
    def plot_correlation_heatmap(df, columns=None, figsize=(12, 10), annot=False):
        """
        Tracer une heatmap de corrélation.
        
        Args:
            df (pd.DataFrame): DataFrame
            columns (list): Colonnes à inclure (toutes si None)
            figsize (tuple): Taille de la figure
            annot (bool): Afficher les valeurs
            
        Returns:
            matplotlib.figure.Figure: Figure créée
        """
        if columns is None:
            columns = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
        
        corr = df[columns].corr()
        
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.heatmap(corr, annot=annot, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
                   fmt='.2f' if annot else '')
        
        ax.set_title('Matrice de Corrélation', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        return fig


class FeatureImportancePlots:
    """Classe pour visualiser l'importance des features."""
    
    @staticmethod
    def plot_feature_importance(model, feature_names, top_n=20, figsize=(12, 8)):
        """
        Tracer l'importance des features.
        
        Args:
            model: Modèle avec feature_importances_
            feature_names (list): Noms des features
            top_n (int): Nombre de features à afficher
            figsize (tuple): Taille de la figure
            
        Returns:
            matplotlib.figure.Figure: Figure créée
        """
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        else:
            print("⚠️  Le modèle n'a pas d'attribut feature_importances_")
            return None
        
        # Créer un DataFrame pour faciliter le tri
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).head(top_n)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(importance_df)))
        ax.barh(range(len(importance_df)), importance_df['importance'], color=colors)
        ax.set_yticks(range(len(importance_df)))
        ax.set_yticklabels(importance_df['feature'])
        ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
        ax.set_title(f'Top {top_n} Features les Plus Importantes', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.grid(alpha=0.3, axis='x')
        
        # Ajouter les valeurs
        for i, v in enumerate(importance_df['importance']):
            ax.text(v, i, f' {v:.4f}', va='center', fontweight='bold', fontsize=9)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_feature_importance_comparison(models_dict, feature_names, top_n=15, figsize=(14, 10)):
        """
        Comparer l'importance des features entre plusieurs modèles.
        
        Args:
            models_dict (dict): Dict avec {model_name: model}
            feature_names (list): Noms des features
            top_n (int): Nombre de features à afficher
            figsize (tuple): Taille de la figure
            
        Returns:
            matplotlib.figure.Figure: Figure créée
        """
        n_models = len(models_dict)
        fig, axes = plt.subplots(1, n_models, figsize=figsize, sharey=False)
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, model) in enumerate(models_dict.items()):
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': importances
                }).sort_values('importance', ascending=False).head(top_n)
                
                axes[idx].barh(range(len(importance_df)), importance_df['importance'], 
                              color='#3498db')
                axes[idx].set_yticks(range(len(importance_df)))
                axes[idx].set_yticklabels(importance_df['feature'])
                axes[idx].set_xlabel('Importance', fontweight='bold')
                axes[idx].set_title(model_name, fontweight='bold')
                axes[idx].grid(alpha=0.3, axis='x')
        
        plt.suptitle('Comparaison de l\'Importance des Features', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        return fig


class InteractivePlots:
    """Classe pour créer des visualisations interactives avec Plotly."""
    
    @staticmethod
    def create_interactive_scatter(df, x_col, y_col, color_col=None, title="Scatter Plot"):
        """
        Créer un scatter plot interactif.
        
        Args:
            df (pd.DataFrame): DataFrame
            x_col (str): Colonne X
            y_col (str): Colonne Y
            color_col (str): Colonne pour la couleur
            title (str): Titre du graphique
            
        Returns:
            plotly.graph_objects.Figure: Figure Plotly
        """
        if color_col:
            fig = px.scatter(df, x=x_col, y=y_col, color=color_col,
                           title=title, template='plotly_white')
        else:
            fig = px.scatter(df, x=x_col, y=y_col, title=title,
                           template='plotly_white')
        
        fig.update_layout(
            font=dict(size=12),
            title_font_size=16,
            showlegend=True
        )
        
        return fig
    
    @staticmethod
    def create_interactive_histogram(df, column, nbins=50, title="Histogram"):
        """
        Créer un histogramme interactif.
        
        Args:
            df (pd.DataFrame): DataFrame
            column (str): Colonne à visualiser
            nbins (int): Nombre de bins
            title (str): Titre
            
        Returns:
            plotly.graph_objects.Figure: Figure Plotly
        """
        fig = px.histogram(df, x=column, nbins=nbins, title=title,
                          template='plotly_white')
        
        fig.update_layout(
            font=dict(size=12),
            title_font_size=16,
            showlegend=False
        )
        
        return fig


class ReportGenerator:
    """Classe pour générer des rapports visuels."""
    
    @staticmethod
    def create_summary_report(df, target_col, save_path=None):
        """
        Créer un rapport visuel résumé du dataset.
        
        Args:
            df (pd.DataFrame): DataFrame
            target_col (str): Colonne cible
            save_path (str ou Path): Chemin pour sauvegarder
            
        Returns:
            matplotlib.figure.Figure: Figure créée
        """
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Distribution de la target
        ax1 = fig.add_subplot(gs[0, 0])
        target_counts = df[target_col].value_counts()
        ax1.pie(target_counts, labels=target_counts.index, autopct='%1.1f%%',
               colors=['#2ecc71', '#e74c3c'])
        ax1.set_title('Distribution de la Target', fontweight='bold')
        
        # 2. Valeurs manquantes
        ax2 = fig.add_subplot(gs[0, 1:])
        missing = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False).head(15)
        if len(missing) > 0:
            ax2.barh(range(len(missing)), missing.values, color='#e74c3c')
            ax2.set_yticks(range(len(missing)))
            ax2.set_yticklabels(missing.index)
            ax2.set_xlabel('% Missing', fontweight='bold')
            ax2.set_title('Top 15 Colonnes avec Valeurs Manquantes', fontweight='bold')
            ax2.grid(alpha=0.3, axis='x')
        
        # 3. Types de données
        ax3 = fig.add_subplot(gs[1, 0])
        dtype_counts = df.dtypes.value_counts()
        ax3.bar(range(len(dtype_counts)), dtype_counts.values, color='#3498db')
        ax3.set_xticks(range(len(dtype_counts)))
        ax3.set_xticklabels([str(dt) for dt in dtype_counts.index], rotation=45)
        ax3.set_ylabel('Count', fontweight='bold')
        ax3.set_title('Types de Données', fontweight='bold')
        ax3.grid(alpha=0.3, axis='y')
        
        # 4-9. Distributions de quelques variables numériques
        numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
        if target_col in numerical_cols:
            numerical_cols.remove(target_col)
        
        for i, col in enumerate(numerical_cols[:6]):
            row = 1 + (i // 3)
            col_pos = (i % 3)
            ax = fig.add_subplot(gs[row, col_pos])
            
            ax.hist(df[col].dropna(), bins=30, color='#9b59b6', edgecolor='black', alpha=0.7)
            ax.set_xlabel(col, fontweight='bold', fontsize=9)
            ax.set_ylabel('Count', fontweight='bold', fontsize=9)
            ax.set_title(f'Distribution: {col}', fontweight='bold', fontsize=10)
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=8)
        
        fig.suptitle('Rapport Résumé du Dataset', fontsize=18, fontweight='bold')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Rapport sauvegardé: {save_path}")
        
        return fig


if __name__ == "__main__":
    # Exemple d'utilisation
    print("Module visualization.py")
    print("Fonctionnalités: DataDistributionPlots, CorrelationPlots, FeatureImportancePlots,")
    print("                 InteractivePlots, ReportGenerator")
