"""Audit 6: smoke-test every class/function in src/ against a real 20k-row sample. Read-only."""
import sys, warnings, pandas as pd, numpy as np
from pathlib import Path
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path('.').resolve()))
res = []


def t(label, fn):
    try:
        out = fn()
        res.append((label, 'PASS', str(out)[:160]))
        print(f'PASS  {label}: {str(out)[:120]}')
    except Exception as e:
        res.append((label, 'FAIL', f'{type(e).__name__}: {e}'))
        print(f'FAIL  {label}: {type(e).__name__}: {e}')


t('import config', lambda: __import__('config').RANDOM_STATE)
from src.data_processing import DataLoader, DataCleaner, DataSplitter, DataScaler, get_feature_types
from src.feature_engineering import (FinancialFeatures, DocumentFeatures, ExternalSourceFeatures,
                                     TimeFeatures, PolynomialFeatureCreator, FeatureEngineeringPipeline)
from src.modeling import (ModelTrainer, ModelSaver, ModelFactory)
from src.evaluation import (ModelEvaluator, ConfusionMatrixPlotter, ROCCurvePlotter,
                            PrecisionRecallPlotter, BusinessMetrics, ModelComparison)
from src.visualization import (DataDistributionPlots, CorrelationPlots, FeatureImportancePlots,
                               InteractivePlots, ReportGenerator)
print('all src modules import OK\n')

RAW = Path('data/raw/home-credit-default-risk')
df = pd.read_csv(RAW / 'application_train.csv', nrows=20000)

t('DataLoader.load_application_data(train=True)',
  lambda: DataLoader(str(RAW)).load_application_data(True).shape)
t('DataLoader.load_application_train()  [method called by 02_Preprocessing]',
  lambda: DataLoader(str(RAW)).load_application_train())

t('get_feature_types', lambda: {k: len(v) for k, v in get_feature_types(df).items()})
t('DataCleaner.handle_missing_values(simple)',
  lambda: int(DataCleaner.handle_missing_values(df, 'simple').isnull().sum().sum()))
t('DataCleaner.handle_missing_values(drop)', lambda: DataCleaner.handle_missing_values(df, 'drop', 0.5).shape)
t('DataCleaner.remove_outliers(iqr)', lambda: float(DataCleaner.remove_outliers(df, ['AMT_CREDIT'], 'iqr').AMT_CREDIT.max()))
t('DataCleaner.encode_categorical(label)', lambda: int(DataCleaner.encode_categorical(df, 'label').select_dtypes('object').shape[1]))
t('DataCleaner.encode_categorical(onehot)', lambda: DataCleaner.encode_categorical(df, 'onehot').shape)

fe = FinancialFeatures.create_ratios(df)
t('FinancialFeatures.create_ratios', lambda: [c for c in fe.columns if c not in df.columns])
fe2 = FinancialFeatures.create_age_features(fe)
t('FinancialFeatures.create_age_features', lambda: [c for c in fe2.columns if c not in fe.columns])
t('FinancialFeatures.create_family_features',
  lambda: [c for c in FinancialFeatures.create_family_features(df).columns if c not in df.columns])
t('DocumentFeatures.create_document_count',
  lambda: DocumentFeatures.create_document_count(df).DOCUMENT_COUNT.describe().round(3).to_dict())
t('ExternalSourceFeatures.create_external_source_features',
  lambda: [c for c in ExternalSourceFeatures.create_external_source_features(df).columns if c not in df.columns])
t('TimeFeatures.create_time_since_features',
  lambda: [c for c in TimeFeatures.create_time_since_features(df).columns if c not in df.columns])
t('PolynomialFeatureCreator.create_polynomial_features',
  lambda: PolynomialFeatureCreator.create_polynomial_features(
      df, ['AMT_CREDIT', 'AMT_ANNUITY', 'AMT_INCOME_TOTAL'], 2, True).shape)
full = FeatureEngineeringPipeline.apply_all_transformations(df, verbose=False)
t('FeatureEngineeringPipeline.apply_all_transformations',
  lambda: (df.shape, full.shape, {str(k): int(v) for k, v in full.dtypes.value_counts().items()}))
t('  -> AGE_GROUP dtype produced by the pipeline', lambda: str(full.AGE_GROUP.dtype))


def e2e():
    d = DataCleaner.handle_missing_values(df, 'simple')
    d = DataCleaner.encode_categorical(d, 'label')
    d = FeatureEngineeringPipeline.apply_all_transformations(d, verbose=False)
    Xtr, Xv, Xte, ytr, yv, yte = DataSplitter.split_data(d, 'TARGET')
    Xtr, Xv, Xte, sc = DataScaler.scale_features(Xtr, Xv, Xte, 'standard')
    m = ModelFactory.create_model('lgb', n_estimators=30)
    m = ModelTrainer.train_model(m, Xtr, ytr, 'LGB-smoke')
    pr = m.predict_proba(Xte)[:, 1]
    from sklearn.metrics import roc_auc_score
    return f'AUC={roc_auc_score(yte, pr):.4f} shapes {Xtr.shape}'


t('END-TO-END documented pipeline (examples.py Example 1 logic)', e2e)

for k in ['logistic', 'decision_tree', 'rf', 'gb', 'xgb', 'lgb', 'catboost', 'mlp']:
    t(f'ModelFactory.create_model({k!r})', lambda k=k: type(ModelFactory.create_model(k)).__name__)

y = np.random.default_rng(0).integers(0, 2, 1000)
pr = np.random.default_rng(1).random(1000)
t('ModelEvaluator.calculate_metrics',
  lambda: {k: round(v, 3) for k, v in ModelEvaluator.calculate_metrics(y, (pr > .5).astype(int), pr).items()})
t('ModelEvaluator.get_classification_report',
  lambda: ModelEvaluator.get_classification_report(y, (pr > .5).astype(int))[:60].replace('\n', ' '))
t('BusinessMetrics.calculate_business_cost',
  lambda: BusinessMetrics.calculate_business_cost(y, (pr > .5).astype(int)))
import matplotlib
matplotlib.use('Agg')
t('ConfusionMatrixPlotter.plot_confusion_matrix',
  lambda: type(ConfusionMatrixPlotter.plot_confusion_matrix(y, (pr > .5).astype(int))).__name__)
t('ROCCurvePlotter.plot_roc_curve', lambda: type(ROCCurvePlotter.plot_roc_curve(y, pr)).__name__)
t('ROCCurvePlotter.plot_multiple_roc_curves',
  lambda: type(ROCCurvePlotter.plot_multiple_roc_curves({'a': (y, pr)})).__name__)
t('PrecisionRecallPlotter.plot_precision_recall_curve',
  lambda: type(PrecisionRecallPlotter.plot_precision_recall_curve(y, pr)).__name__)
mm = {'A': ModelEvaluator.calculate_metrics(y, (pr > .5).astype(int), pr),
      'B': ModelEvaluator.calculate_metrics(y, (pr > .6).astype(int), pr)}
cd = ModelComparison.create_comparison_table(mm)
t('ModelComparison.create_comparison_table', lambda: cd.shape)
t('ModelComparison.plot_model_comparison', lambda: type(ModelComparison.plot_model_comparison(cd)).__name__)
t('DataDistributionPlots.plot_numerical_distribution',
  lambda: type(DataDistributionPlots.plot_numerical_distribution(df, 'AMT_CREDIT', 'TARGET')).__name__)
t('DataDistributionPlots.plot_categorical_distribution',
  lambda: type(DataDistributionPlots.plot_categorical_distribution(df, 'NAME_INCOME_TYPE', 'TARGET')).__name__)
t('CorrelationPlots.plot_correlation_heatmap',
  lambda: type(CorrelationPlots.plot_correlation_heatmap(df, ['AMT_CREDIT', 'AMT_ANNUITY', 'TARGET'])).__name__)
import lightgbm as lgb
mdl = lgb.LGBMClassifier(n_estimators=10, verbose=-1).fit(df[['AMT_CREDIT', 'AMT_ANNUITY']].fillna(0), df.TARGET)
t('FeatureImportancePlots.plot_feature_importance',
  lambda: type(FeatureImportancePlots.plot_feature_importance(mdl, ['AMT_CREDIT', 'AMT_ANNUITY'], 2)).__name__)
t('FeatureImportancePlots.plot_feature_importance_comparison',
  lambda: type(FeatureImportancePlots.plot_feature_importance_comparison({'m': mdl}, ['AMT_CREDIT', 'AMT_ANNUITY'], 2)).__name__)
t('InteractivePlots.create_interactive_scatter',
  lambda: type(InteractivePlots.create_interactive_scatter(df.head(100), 'AMT_CREDIT', 'AMT_ANNUITY')).__name__)
t('InteractivePlots.create_interactive_histogram',
  lambda: type(InteractivePlots.create_interactive_histogram(df.head(100), 'AMT_CREDIT')).__name__)
t('ReportGenerator.create_summary_report',
  lambda: type(ReportGenerator.create_summary_report(df.head(2000), 'TARGET')).__name__)
t('ModelSaver.save_model + load_model',
  lambda: ModelSaver.load_model(ModelSaver.save_model(mdl, 'smoke_test_tmp', str(Path('reports/logs')))) is not None)
t('ModelTrainer.cross_validate_model',
  lambda: ModelTrainer.cross_validate_model(ModelFactory.create_model('logistic'),
                                            df[['AMT_CREDIT', 'AMT_ANNUITY']].fillna(0).head(3000),
                                            df.TARGET.head(3000), 3))

out = pd.DataFrame(res, columns=['item', 'status', 'detail'])
out.to_csv('reports/tables/src_module_smoketest.csv', index=False)
print(f'\n===== {(out.status == "PASS").sum()} PASS / {(out.status == "FAIL").sum()} FAIL of {len(out)} =====')
print(out[out.status == 'FAIL'].to_string(index=False))
