"""
Exemples d'utilisation des modules du projet.

Ce fichier contient des exemples pratiques pour utiliser
les différentes fonctionnalités du projet.
"""

# ============================================================================
# EXEMPLE 1: Pipeline Complet de A à Z
# ============================================================================

def exemple_pipeline_complet():
    """Exemple de pipeline ML complet du chargement à l'évaluation."""
    
    print("=" * 80)
    print("EXEMPLE 1: PIPELINE COMPLET")
    print("=" * 80)
    
    # Imports
    from src.data_processing import DataLoader, DataCleaner, DataSplitter, DataScaler
    from src.feature_engineering import FeatureEngineeringPipeline
    from src.modeling import ModelFactory, ModelTrainer
    from src.evaluation import ModelEvaluator, ROCCurvePlotter, ConfusionMatrixPlotter
    from pathlib import Path
    
    # 1. Chargement
    print("\n1️⃣ Chargement des données...")
    loader = DataLoader('data/raw')
    df = loader.load_application_data(train=True)
    
    # 2. Nettoyage
    print("\n2️⃣ Nettoyage des données...")
    cleaner = DataCleaner()
    df = cleaner.handle_missing_values(df, strategy='simple')
    df = cleaner.encode_categorical(df, method='label')
    
    # 3. Feature Engineering
    print("\n3️⃣ Feature Engineering...")
    df = FeatureEngineeringPipeline.apply_all_transformations(df, verbose=True)
    
    # 4. Split
    print("\n4️⃣ Division des données...")
    splitter = DataSplitter()
    X_train, X_val, X_test, y_train, y_val, y_test = splitter.split_data(
        df, 'TARGET', test_size=0.2, val_size=0.2, random_state=42
    )
    
    # 5. Scaling
    print("\n5️⃣ Scaling des features...")
    scaler_obj = DataScaler()
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = scaler_obj.scale_features(
        X_train, X_val, X_test, method='standard'
    )
    
    # 6. Modélisation
    print("\n6️⃣ Entraînement du modèle...")
    model = ModelFactory.create_model('xgb', n_estimators=100, learning_rate=0.1)
    trainer = ModelTrainer()
    model = trainer.train_model(model, X_train_scaled, y_train, "XGBoost")
    
    # 7. Prédiction
    print("\n7️⃣ Prédictions...")
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    # 8. Évaluation
    print("\n8️⃣ Évaluation...")
    evaluator = ModelEvaluator()
    metrics = evaluator.calculate_metrics(y_test, y_pred, y_pred_proba)
    evaluator.print_metrics(metrics, "XGBoost")
    
    # 9. Visualisations
    print("\n9️⃣ Génération des visualisations...")
    figures_path = Path('reports/figures')
    
    roc_plotter = ROCCurvePlotter()
    roc_plotter.plot_roc_curve(y_test, y_pred_proba, "XGBoost", 
                               save_path=figures_path / 'roc_curve_xgb.png')
    
    cm_plotter = ConfusionMatrixPlotter()
    cm_plotter.plot_confusion_matrix(y_test, y_pred, "XGBoost",
                                     save_path=figures_path / 'confusion_matrix_xgb.png')
    
    print("\n✅ Pipeline complet terminé!")


# ============================================================================
# EXEMPLE 2: Comparaison de Plusieurs Modèles
# ============================================================================

def exemple_comparaison_modeles():
    """Comparer plusieurs modèles et visualiser les résultats."""
    
    print("=" * 80)
    print("EXEMPLE 2: COMPARAISON DE MODÈLES")
    print("=" * 80)
    
    from src.data_processing import DataLoader, DataCleaner, DataSplitter
    from src.modeling import ModelFactory, ModelTrainer
    from src.evaluation import ModelEvaluator, ModelComparison, ROCCurvePlotter
    from pathlib import Path
    
    # Préparer les données (simplifié)
    loader = DataLoader('data/raw')
    df = loader.load_application_data()
    
    cleaner = DataCleaner()
    df = cleaner.handle_missing_values(df, strategy='simple')
    df = cleaner.encode_categorical(df, method='label')
    
    splitter = DataSplitter()
    X_train, X_val, X_test, y_train, y_val, y_test = splitter.split_data(df, 'TARGET')
    
    # Modèles à comparer
    models_config = {
        'Logistic Regression': {'type': 'logistic', 'params': {}},
        'Random Forest': {'type': 'rf', 'params': {'n_estimators': 100}},
        'XGBoost': {'type': 'xgb', 'params': {'n_estimators': 100}},
        'LightGBM': {'type': 'lgb', 'params': {'n_estimators': 100}},
        'CatBoost': {'type': 'catboost', 'params': {'n_estimators': 100}}
    }
    
    # Entraîner et évaluer
    results_metrics = {}
    results_roc = {}
    trainer = ModelTrainer()
    evaluator = ModelEvaluator()
    
    for model_name, config in models_config.items():
        print(f"\n📊 {model_name}...")
        
        # Créer et entraîner
        model = ModelFactory.create_model(config['type'], **config['params'])
        model = trainer.train_model(model, X_train, y_train, model_name)
        
        # Prédire
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # Évaluer
        metrics = evaluator.calculate_metrics(y_test, y_pred, y_pred_proba)
        results_metrics[model_name] = metrics
        results_roc[model_name] = (y_test, y_pred_proba)
        
        evaluator.print_metrics(metrics, model_name)
    
    # Comparaison
    print("\n📊 Tableau comparatif:")
    comparison = ModelComparison()
    comparison_df = comparison.create_comparison_table(results_metrics)
    print(comparison_df)
    
    # Visualisation comparative
    figures_path = Path('reports/figures')
    comparison.plot_model_comparison(comparison_df, metric='roc_auc',
                                    save_path=figures_path / 'model_comparison.png')
    
    # ROC curves multiples
    roc_plotter = ROCCurvePlotter()
    roc_plotter.plot_multiple_roc_curves(results_roc,
                                        save_path=figures_path / 'roc_curves_comparison.png')
    
    print("\n✅ Comparaison terminée!")


# ============================================================================
# EXEMPLE 3: Feature Engineering Avancé
# ============================================================================

def exemple_feature_engineering():
    """Démonstration du feature engineering."""
    
    print("=" * 80)
    print("EXEMPLE 3: FEATURE ENGINEERING")
    print("=" * 80)
    
    from src.data_processing import DataLoader
    from src.feature_engineering import (
        FinancialFeatures, 
        ExternalSourceFeatures,
        DocumentFeatures,
        TimeFeatures
    )
    import pandas as pd
    
    # Charger les données
    loader = DataLoader('data/raw')
    df = loader.load_application_data()
    
    print(f"\n📊 Dimensions initiales: {df.shape}")
    
    # 1. Features financières
    print("\n💰 Création de features financières...")
    df = FinancialFeatures.create_ratios(df)
    df = FinancialFeatures.create_age_features(df)
    df = FinancialFeatures.create_family_features(df)
    
    # 2. Features de documents
    print("\n📄 Création de features de documents...")
    df = DocumentFeatures.create_document_count(df)
    
    # 3. Features de sources externes
    print("\n🔍 Création de features de sources externes...")
    df = ExternalSourceFeatures.create_external_source_features(df)
    
    # 4. Features temporelles
    print("\n⏰ Création de features temporelles...")
    df = TimeFeatures.create_time_since_features(df)
    
    print(f"\n📊 Dimensions finales: {df.shape}")
    print(f"✅ {df.shape[1] - loader.load_application_data().shape[1]} nouvelles features créées!")
    
    # Afficher quelques nouvelles features
    new_features = [col for col in df.columns 
                   if col not in loader.load_application_data().columns]
    print(f"\n🆕 Exemples de nouvelles features:")
    for i, feat in enumerate(new_features[:10], 1):
        print(f"   {i}. {feat}")


# ============================================================================
# EXEMPLE 4: Gestion du Déséquilibre avec SMOTE
# ============================================================================

def exemple_resampling():
    """Exemple d'utilisation de SMOTE et autres techniques."""
    
    print("=" * 80)
    print("EXEMPLE 4: GESTION DU DÉSÉQUILIBRE")
    print("=" * 80)
    
    from src.data_processing import DataLoader, DataCleaner, DataSplitter
    from src.modeling import ModelFactory
    from src.evaluation import ModelEvaluator
    from imblearn.over_sampling import SMOTE, ADASYN
    from imblearn.under_sampling import NearMiss
    from imblearn.combine import SMOTETomek
    import pandas as pd
    
    # Préparer les données
    loader = DataLoader('data/raw')
    df = loader.load_application_data()
    
    cleaner = DataCleaner()
    df = cleaner.handle_missing_values(df, strategy='simple')
    df = cleaner.encode_categorical(df, method='label')
    
    splitter = DataSplitter()
    X_train, _, X_test, y_train, _, y_test = splitter.split_data(df, 'TARGET')
    
    print(f"\n📊 Distribution originale:")
    print(f"   Classe 0: {(y_train == 0).sum()} ({(y_train == 0).sum() / len(y_train) * 100:.1f}%)")
    print(f"   Classe 1: {(y_train == 1).sum()} ({(y_train == 1).sum() / len(y_train) * 100:.1f}%)")
    
    # Techniques de rééchantillonnage
    resamplers = {
        'Original (No Resampling)': None,
        'SMOTE': SMOTE(random_state=42),
        'ADASYN': ADASYN(random_state=42),
        'NearMiss': NearMiss(version=2),
        'SMOTETomek': SMOTETomek(random_state=42)
    }
    
    results = {}
    model_type = 'lgb'  # LightGBM rapide pour les tests
    
    for name, resampler in resamplers.items():
        print(f"\n🔄 Test avec {name}...")
        
        # Appliquer le rééchantillonnage
        if resampler is None:
            X_resampled, y_resampled = X_train, y_train
        else:
            X_resampled, y_resampled = resampler.fit_resample(X_train, y_train)
        
        print(f"   Après rééchantillonnage: {X_resampled.shape[0]} samples")
        print(f"   Classe 0: {(y_resampled == 0).sum()}")
        print(f"   Classe 1: {(y_resampled == 1).sum()}")
        
        # Entraîner le modèle
        model = ModelFactory.create_model(model_type, n_estimators=50)
        model.fit(X_resampled, y_resampled)
        
        # Évaluer
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        evaluator = ModelEvaluator()
        metrics = evaluator.calculate_metrics(y_test, y_pred, y_pred_proba)
        results[name] = metrics
        
        print(f"   ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"   F1-Score: {metrics['f1_score']:.4f}")
    
    # Tableau comparatif
    print("\n📊 Comparaison des techniques de rééchantillonnage:")
    comparison_df = pd.DataFrame(results).T
    print(comparison_df)
    
    print("\n✅ Test de rééchantillonnage terminé!")


# ============================================================================
# EXEMPLE 5: Interprétabilité avec Feature Importance
# ============================================================================

def exemple_interpretabilite():
    """Analyser l'importance des features."""
    
    print("=" * 80)
    print("EXEMPLE 5: INTERPRÉTABILITÉ")
    print("=" * 80)
    
    from src.data_processing import DataLoader, DataCleaner, DataSplitter
    from src.feature_engineering import FeatureEngineeringPipeline
    from src.modeling import ModelFactory
    from src.visualization import FeatureImportancePlots
    from pathlib import Path
    
    # Préparer les données
    loader = DataLoader('data/raw')
    df = loader.load_application_data()
    
    cleaner = DataCleaner()
    df = cleaner.handle_missing_values(df, strategy='simple')
    df = cleaner.encode_categorical(df, method='label')
    
    df = FeatureEngineeringPipeline.apply_all_transformations(df, verbose=False)
    
    splitter = DataSplitter()
    X_train, _, X_test, y_train, _, y_test = splitter.split_data(df, 'TARGET')
    
    # Entraîner plusieurs modèles
    models = {
        'Random Forest': ModelFactory.create_model('rf', n_estimators=50),
        'XGBoost': ModelFactory.create_model('xgb', n_estimators=50),
        'LightGBM': ModelFactory.create_model('lgb', n_estimators=50)
    }
    
    for name, model in models.items():
        print(f"\n🌳 Entraînement {name}...")
        model.fit(X_train, y_train)
    
    # Visualiser l'importance
    print("\n📊 Génération des visualisations d'importance...")
    plotter = FeatureImportancePlots()
    figures_path = Path('reports/figures')
    
    # Une figure par modèle
    for name, model in models.items():
        plotter.plot_feature_importance(
            model, 
            X_train.columns.tolist(),
            top_n=20,
            figsize=(12, 8)
        )
        
    # Comparaison
    plotter.plot_feature_importance_comparison(
        models,
        X_train.columns.tolist(),
        top_n=15
    )
    
    print("\n✅ Analyse d'interprétabilité terminée!")


# ============================================================================
# EXEMPLE 6: Sauvegarde et Chargement de Modèles
# ============================================================================

def exemple_sauvegarde_modele():
    """Sauvegarder et charger un modèle."""
    
    print("=" * 80)
    print("EXEMPLE 6: SAUVEGARDE ET CHARGEMENT")
    print("=" * 80)
    
    from src.data_processing import DataLoader, DataCleaner, DataSplitter
    from src.modeling import ModelFactory, ModelTrainer, ModelSaver
    from pathlib import Path
    import joblib
    
    # Préparer les données
    loader = DataLoader('data/raw')
    df = loader.load_application_data()
    
    cleaner = DataCleaner()
    df = cleaner.handle_missing_values(df, strategy='simple')
    df = cleaner.encode_categorical(df, method='label')
    
    splitter = DataSplitter()
    X_train, _, X_test, y_train, _, y_test = splitter.split_data(df, 'TARGET')
    
    # Entraîner
    print("\n🔄 Entraînement du modèle...")
    model = ModelFactory.create_model('xgb', n_estimators=100)
    trainer = ModelTrainer()
    model = trainer.train_model(model, X_train, y_train, "XGBoost")
    
    # Sauvegarder
    print("\n💾 Sauvegarde du modèle...")
    saver = ModelSaver()
    model_path = saver.save_model(model, 'xgboost_final', 'models/')
    
    # Charger
    print("\n📂 Chargement du modèle...")
    loaded_model = saver.load_model(model_path)
    
    # Vérifier que c'est le même
    y_pred_original = model.predict_proba(X_test)[:, 1]
    y_pred_loaded = loaded_model.predict_proba(X_test)[:, 1]
    
    import numpy as np
    if np.allclose(y_pred_original, y_pred_loaded):
        print("✅ Le modèle chargé produit les mêmes prédictions!")
    else:
        print("❌ Erreur: prédictions différentes!")
    
    print(f"\n📁 Modèle sauvegardé dans: {model_path}")


# ============================================================================
# POINT D'ENTRÉE
# ============================================================================

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════════╗
║              EXEMPLES D'UTILISATION - CREDIT RISK ML                     ║
╚══════════════════════════════════════════════════════════════════════════╝

Choisissez un exemple à exécuter:

1. Pipeline complet (chargement → évaluation)
2. Comparaison de plusieurs modèles
3. Feature Engineering avancé
4. Gestion du déséquilibre (SMOTE, ADASYN, etc.)
5. Interprétabilité (Feature Importance)
6. Sauvegarde et chargement de modèles
    """)
    
    choix = input("Votre choix (1-6): ")
    
    exemples = {
        '1': exemple_pipeline_complet,
        '2': exemple_comparaison_modeles,
        '3': exemple_feature_engineering,
        '4': exemple_resampling,
        '5': exemple_interpretabilite,
        '6': exemple_sauvegarde_modele
    }
    
    if choix in exemples:
        exemples[choix]()
    else:
        print("❌ Choix invalide!")
