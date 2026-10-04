"""
Module d'évaluation des modèles pour le projet de crédit risk.

Ce module contient des fonctions pour évaluer les performances des modèles
avec différentes métriques et visualisations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score,
    accuracy_score
)
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """Classe pour évaluer les performances des modèles."""
    
    @staticmethod
    def calculate_metrics(y_true, y_pred, y_pred_proba=None):
        """
        Calculer toutes les métriques de performance.
        
        Args:
            y_true: Vraies valeurs
            y_pred: Prédictions binaires
            y_pred_proba: Probabilités prédites (optionnel)
            
        Returns:
            dict: Dictionnaire avec toutes les métriques
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0)
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
            metrics['avg_precision'] = average_precision_score(y_true, y_pred_proba)
        
        return metrics
    
    @staticmethod
    def print_metrics(metrics, model_name="Model"):
        """
        Afficher les métriques de façon formatée.
        
        Args:
            metrics (dict): Dictionnaire des métriques
            model_name (str): Nom du modèle
        """
        print("=" * 80)
        print(f"MÉTRIQUES DE PERFORMANCE - {model_name}")
        print("=" * 80)
        
        for metric_name, value in metrics.items():
            print(f"{metric_name.upper():<20}: {value:.4f}")
        
        print("=" * 80)
    
    @staticmethod
    def get_classification_report(y_true, y_pred, target_names=None):
        """
        Obtenir le rapport de classification détaillé.
        
        Args:
            y_true: Vraies valeurs
            y_pred: Prédictions
            target_names (list): Noms des classes
            
        Returns:
            str: Rapport de classification
        """
        if target_names is None:
            target_names = ['No Default', 'Default']
        
        report = classification_report(y_true, y_pred, target_names=target_names)
        return report


class ConfusionMatrixPlotter:
    """Classe pour visualiser les matrices de confusion."""
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, model_name="Model", save_path=None):
        """
        Tracer la matrice de confusion.
        
        Args:
            y_true: Vraies valeurs
            y_pred: Prédictions
            model_name (str): Nom du modèle
            save_path (str ou Path): Chemin pour sauvegarder la figure
            
        Returns:
            matplotlib.figure.Figure: Figure créée
        """
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Normaliser pour obtenir les pourcentages
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Créer le heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True, ax=ax)
        
        # Ajouter les pourcentages
        for i in range(2):
            for j in range(2):
                text = ax.text(j + 0.5, i + 0.7, f'({cm_normalized[i, j]*100:.1f}%)',
                              ha="center", va="center", color="gray", fontsize=10)
        
        ax.set_title(f'Matrice de Confusion - {model_name}', fontsize=14, fontweight='bold', pad=20)
        ax.set_ylabel('Vraies Valeurs', fontsize=12, fontweight='bold')
        ax.set_xlabel('Prédictions', fontsize=12, fontweight='bold')
        ax.set_xticklabels(['Pas de Défaut (0)', 'Défaut (1)'])
        ax.set_yticklabels(['Pas de Défaut (0)', 'Défaut (1)'])
        
        # Ajouter des annotations
        tn, fp, fn, tp = cm.ravel()
        textstr = f'TN: {tn:,}  |  FP: {fp:,}\nFN: {fn:,}  |  TP: {tp:,}'
        ax.text(0.5, -0.15, textstr, transform=ax.transAxes,
                fontsize=11, ha='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Matrice de confusion sauvegardée: {save_path}")
        
        return fig


class ROCCurvePlotter:
    """Classe pour tracer les courbes ROC."""
    
    @staticmethod
    def plot_roc_curve(y_true, y_pred_proba, model_name="Model", save_path=None):
        """
        Tracer la courbe ROC.
        
        Args:
            y_true: Vraies valeurs
            y_pred_proba: Probabilités prédites
            model_name (str): Nom du modèle
            save_path (str ou Path): Chemin pour sauvegarder la figure
            
        Returns:
            matplotlib.figure.Figure: Figure créée
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Tracer la courbe ROC
        ax.plot(fpr, tpr, color='#e74c3c', lw=2, 
                label=f'ROC Curve (AUC = {roc_auc:.4f})')
        
        # Ligne de référence (random)
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier (AUC = 0.5000)')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Taux de Faux Positifs (FPR)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Taux de Vrais Positifs (TPR)', fontsize=12, fontweight='bold')
        ax.set_title(f'Courbe ROC - {model_name}', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Courbe ROC sauvegardée: {save_path}")
        
        return fig
    
    @staticmethod
    def plot_multiple_roc_curves(models_results, save_path=None):
        """
        Tracer plusieurs courbes ROC sur le même graphique.
        
        Args:
            models_results (dict): Dict avec {model_name: (y_true, y_pred_proba)}
            save_path (str ou Path): Chemin pour sauvegarder la figure
            
        Returns:
            matplotlib.figure.Figure: Figure créée
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
        
        for i, (model_name, (y_true, y_pred_proba)) in enumerate(models_results.items()):
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            color = colors[i % len(colors)]
            ax.plot(fpr, tpr, color=color, lw=2,
                   label=f'{model_name} (AUC = {roc_auc:.4f})')
        
        # Ligne de référence
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
               label='Random Classifier (AUC = 0.5000)')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Taux de Faux Positifs (FPR)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Taux de Vrais Positifs (TPR)', fontsize=12, fontweight='bold')
        ax.set_title('Comparaison des Courbes ROC', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Courbes ROC comparatives sauvegardées: {save_path}")
        
        return fig


class PrecisionRecallPlotter:
    """Classe pour tracer les courbes Precision-Recall."""
    
    @staticmethod
    def plot_precision_recall_curve(y_true, y_pred_proba, model_name="Model", save_path=None):
        """
        Tracer la courbe Precision-Recall.
        
        Args:
            y_true: Vraies valeurs
            y_pred_proba: Probabilités prédites
            model_name (str): Nom du modèle
            save_path (str ou Path): Chemin pour sauvegarder la figure
            
        Returns:
            matplotlib.figure.Figure: Figure créée
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        avg_precision = average_precision_score(y_true, y_pred_proba)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        ax.plot(recall, precision, color='#3498db', lw=2,
               label=f'PR Curve (AP = {avg_precision:.4f})')
        
        # Baseline (proportion de la classe positive)
        baseline = np.sum(y_true) / len(y_true)
        ax.axhline(y=baseline, color='navy', linestyle='--', lw=2,
                  label=f'Baseline (No Skill = {baseline:.4f})')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall (Sensibilité)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
        ax.set_title(f'Courbe Precision-Recall - {model_name}', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc="best", fontsize=11)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Courbe Precision-Recall sauvegardée: {save_path}")
        
        return fig


class BusinessMetrics:
    """Classe pour calculer les métriques business."""
    
    @staticmethod
    def calculate_business_cost(y_true, y_pred, fp_cost=1000, fn_cost=5000):
        """
        Calculer le coût business total.
        
        Args:
            y_true: Vraies valeurs
            y_pred: Prédictions
            fp_cost (float): Coût d'un faux positif (crédit refusé à tort)
            fn_cost (float): Coût d'un faux négatif (défaut non détecté)
            
        Returns:
            dict: Détails des coûts
        """
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        total_fp_cost = fp * fp_cost
        total_fn_cost = fn * fn_cost
        total_cost = total_fp_cost + total_fn_cost
        
        results = {
            'false_positives': fp,
            'false_negatives': fn,
            'fp_cost': total_fp_cost,
            'fn_cost': total_fn_cost,
            'total_cost': total_cost,
            'avg_cost_per_prediction': total_cost / len(y_true)
        }
        
        return results
    
    @staticmethod
    def print_business_metrics(cost_results):
        """
        Afficher les métriques business.
        
        Args:
            cost_results (dict): Résultats du calcul de coûts
        """
        print("\n" + "=" * 80)
        print("MÉTRIQUES BUSINESS")
        print("=" * 80)
        print(f"Faux Positifs (FP):          {cost_results['false_positives']:,}")
        print(f"Faux Négatifs (FN):          {cost_results['false_negatives']:,}")
        print(f"\nCoût total FP:               {cost_results['fp_cost']:,.2f} €")
        print(f"Coût total FN:               {cost_results['fn_cost']:,.2f} €")
        print(f"\nCoût Total:                  {cost_results['total_cost']:,.2f} €")
        print(f"Coût Moyen par Prédiction:   {cost_results['avg_cost_per_prediction']:.2f} €")
        print("=" * 80)


class ModelComparison:
    """Classe pour comparer plusieurs modèles."""
    
    @staticmethod
    def create_comparison_table(models_metrics):
        """
        Créer un tableau comparatif des performances.
        
        Args:
            models_metrics (dict): Dict avec {model_name: metrics_dict}
            
        Returns:
            pd.DataFrame: Tableau comparatif
        """
        comparison_df = pd.DataFrame(models_metrics).T
        comparison_df = comparison_df.sort_values('roc_auc', ascending=False)
        
        return comparison_df
    
    @staticmethod
    def plot_model_comparison(comparison_df, metric='roc_auc', save_path=None):
        """
        Visualiser la comparaison des modèles.
        
        Args:
            comparison_df (pd.DataFrame): Tableau comparatif
            metric (str): Métrique à visualiser
            save_path (str ou Path): Chemin pour sauvegarder
            
        Returns:
            matplotlib.figure.Figure: Figure créée
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        comparison_df_sorted = comparison_df.sort_values(metric)
        
        colors = ['#e74c3c' if i == len(comparison_df_sorted)-1 else '#3498db' 
                  for i in range(len(comparison_df_sorted))]
        
        ax.barh(range(len(comparison_df_sorted)), comparison_df_sorted[metric], color=colors)
        ax.set_yticks(range(len(comparison_df_sorted)))
        ax.set_yticklabels(comparison_df_sorted.index)
        ax.set_xlabel(metric.upper(), fontsize=12, fontweight='bold')
        ax.set_title(f'Comparaison des Modèles - {metric.upper()}', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.grid(axis='x', alpha=0.3)
        
        # Ajouter les valeurs
        for i, v in enumerate(comparison_df_sorted[metric]):
            ax.text(v, i, f' {v:.4f}', va='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Comparaison des modèles sauvegardée: {save_path}")
        
        return fig


if __name__ == "__main__":
    # Exemple d'utilisation
    print("Module evaluation.py")
    print("Fonctionnalités: ModelEvaluator, ConfusionMatrixPlotter, ROCCurvePlotter,")
    print("                 PrecisionRecallPlotter, BusinessMetrics, ModelComparison")
