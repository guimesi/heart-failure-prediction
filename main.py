#!/usr/bin/env python3
"""
=============================================================
Pipeline Principal de Data Science
Heart Failure Prediction - Projeto Completo
=============================================================

Este script orquestra o pipeline completo:
1. Carregamento de dados (Hugging Face)
2. Análise Exploratória (EDA)
3. Pré-processamento
4. Feature Engineering
5. Treinamento de modelos
6. Avaliação e comparação
7. Geração de relatório

Uso:
    python main.py
=============================================================
"""

import sys
import logging
import warnings
import json
from datetime import datetime
from pathlib import Path

# Suprimir warnings
warnings.filterwarnings("ignore")

# Setup do projeto
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CONFIG, ensure_dirs, TARGET_COLUMN, PROJECT_ROOT as ROOT
from src.data.load_data import load_data, save_processed_data
from src.data.preprocess import DataPreprocessor
from src.features.build_features import FeatureEngineer
from src.models.train import ModelTrainer
from src.models.evaluate import ModelEvaluator
from src.visualization.plots import DataVisualizer


def setup_logging():
    """Configura o sistema de logging."""
    ensure_dirs()
    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"pipeline_{timestamp}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    return logging.getLogger(__name__)


def generate_report(
    comparison_df,
    best_model_name,
    feature_scores,
    quality_report,
    tuning_results,
):
    """Gera um relatório em markdown com os resultados."""
    report_path = ROOT / "reports" / "relatorio_final.md"
    
    timestamp = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    
    # Top features
    top_features = list(feature_scores.items())[:10]
    features_table = "\n".join(
        f"| {i+1} | {name.replace('_', ' ').title()} | {score:.4f} |"
        for i, (name, score) in enumerate(top_features)
    )
    
    # Tabela de modelos
    models_table = comparison_df.to_markdown(index=False, floatfmt=".4f")
    
    report = f"""# 📊 Relatório Final - Heart Failure Prediction

**Data de execução:** {timestamp}  
**Dataset:** Hugging Face - mstz/heart_failure  
**Objetivo:** Prever mortalidade por insuficiência cardíaca

---

## 1. Visão Geral do Dataset

| Métrica | Valor |
|---------|-------|
| Total de amostras | {quality_report['shape'][0]} |
| Total de features | {quality_report['shape'][1]} |
| Linhas duplicadas | {quality_report['duplicated_rows']} |
| Uso de memória | {quality_report['memory_usage_mb']:.2f} MB |

## 2. Comparação de Modelos

{models_table}

## 3. Melhor Modelo

🏆 **{best_model_name.replace('_', ' ').title()}**

### Hiperparâmetros Otimizados
```
{json.dumps(tuning_results.get(best_model_name, {}).get('best_params', {}), indent=2)}
```

## 4. Top 10 Features Mais Importantes

| Rank | Feature | Score |
|------|---------|-------|
{features_table}

## 5. Visualizações Geradas

Todas as visualizações estão disponíveis na pasta `reports/figures/`:

- `01_target_distribution.png` - Distribuição da variável target
- `02_numerical_distributions.png` - Distribuições das variáveis numéricas
- `03_correlation_matrix.png` - Matriz de correlação
- `04_boxplots.png` - Boxplots por classe
- `05_categorical_analysis.png` - Análise de variáveis categóricas
- `06_model_comparison.png` - Comparação de modelos
- `07_confusion_matrices.png` - Matrizes de confusão
- `08_roc_curves.png` - Curvas ROC
- `09_feature_importance.png` - Importância das features
- `10_cv_results.png` - Resultados de cross-validation

## 6. Conclusões

- O modelo **{best_model_name.replace('_', ' ').title()}** apresentou o melhor desempenho geral.
- As features mais discriminativas estão relacionadas a indicadores clínicos chave.
- O pipeline é reprodutível e pode ser reexecutado com `python main.py`.

---

*Relatório gerado automaticamente pelo pipeline de Data Science.*
"""
    
    report_path.write_text(report, encoding="utf-8")
    return report_path


def main():
    """Executa o pipeline completo de Data Science."""
    logger = setup_logging()
    
    logger.info("=" * 70)
    logger.info("🚀 HEART FAILURE PREDICTION - PIPELINE DE DATA SCIENCE")
    logger.info(f"📅 Início: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    logger.info("=" * 70)
    
    start_time = datetime.now()
    
    # ====================================================
    # ETAPA 1: Carregamento de Dados
    # ====================================================
    logger.info("\n" + "=" * 70)
    logger.info("📥 ETAPA 1: CARREGAMENTO DE DADOS")
    logger.info("=" * 70)
    
    df = load_data()
    logger.info(f"   Colunas: {list(df.columns)}")
    logger.info(f"   Shape: {df.shape}")
    logger.info(f"   Dtypes:\n{df.dtypes}")
    
    # ====================================================
    # ETAPA 2: ANÁLISE EXPLORATÓRIA (EDA)
    # ====================================================
    logger.info("\n" + "=" * 70)
    logger.info("🔍 ETAPA 2: ANÁLISE EXPLORATÓRIA (EDA)")
    logger.info("=" * 70)
    
    visualizer = DataVisualizer()
    
    # Estatísticas descritivas
    logger.info("\n📊 Estatísticas Descritivas:")
    logger.info(f"\n{df.describe().to_string()}")
    
    # Gerar gráficos EDA
    eda_paths = visualizer.generate_all_eda_plots(df, TARGET_COLUMN)
    
    # ====================================================
    # ETAPA 3: PRÉ-PROCESSAMENTO
    # ====================================================
    logger.info("\n" + "=" * 70)
    logger.info("🔧 ETAPA 3: PRÉ-PROCESSAMENTO")
    logger.info("=" * 70)
    
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.run_pipeline(df)
    
    # Salvar dados processados
    save_processed_data(X_train, X_test, y_train, y_test)
    
    # ====================================================
    # ETAPA 4: FEATURE ENGINEERING
    # ====================================================
    logger.info("\n" + "=" * 70)
    logger.info("🔨 ETAPA 4: FEATURE ENGINEERING")
    logger.info("=" * 70)
    
    feature_engineer = FeatureEngineer()
    X_train_feat, X_test_feat, feature_scores = feature_engineer.run_pipeline(
        X_train, X_test, y_train,
    )
    
    logger.info(f"   Features antes: {X_train.shape[1]}")
    logger.info(f"   Features depois: {X_train_feat.shape[1]}")
    
    # ====================================================
    # ETAPA 5: TREINAMENTO DE MODELOS
    # ====================================================
    logger.info("\n" + "=" * 70)
    logger.info("🤖 ETAPA 5: TREINAMENTO DE MODELOS")
    logger.info("=" * 70)
    
    trainer = ModelTrainer()
    
    # 5.1 Treinar modelos baseline
    cv_results = trainer.train_baseline_models(X_train_feat, y_train)
    
    # 5.2 Tunar os melhores modelos
    tuning_results = trainer.tune_best_model(X_train_feat, y_train, top_n=2)
    
    # 5.3 Salvar modelos
    trainer.save_models()
    
    # ====================================================
    # ETAPA 6: AVALIAÇÃO DE MODELOS
    # ====================================================
    logger.info("\n" + "=" * 70)
    logger.info("📈 ETAPA 6: AVALIAÇÃO DE MODELOS")
    logger.info("=" * 70)
    
    evaluator = ModelEvaluator()
    comparison_df = evaluator.evaluate_all_models(
        trainer.models, X_test_feat, y_test,
    )
    
    best_model_name = evaluator.get_best_model_name(metric="f1_score")
    logger.info(f"\n🏆 Melhor modelo (F1-Score): {best_model_name}")
    
    # ====================================================
    # ETAPA 7: VISUALIZAÇÕES DE AVALIAÇÃO
    # ====================================================
    logger.info("\n" + "=" * 70)
    logger.info("🎨 ETAPA 7: VISUALIZAÇÕES DE AVALIAÇÃO")
    logger.info("=" * 70)
    
    eval_paths = visualizer.generate_evaluation_plots(
        comparison_df=comparison_df,
        confusion_matrices=evaluator.confusion_matrices,
        roc_data=evaluator.roc_data,
        feature_scores=feature_scores,
        cv_results=cv_results,
    )
    
    # ====================================================
    # ETAPA 8: RELATÓRIO FINAL
    # ====================================================
    logger.info("\n" + "=" * 70)
    logger.info("📝 ETAPA 8: GERANDO RELATÓRIO FINAL")
    logger.info("=" * 70)
    
    report_path = generate_report(
        comparison_df=comparison_df,
        best_model_name=best_model_name,
        feature_scores=feature_scores,
        quality_report=preprocessor.quality_report,
        tuning_results=tuning_results,
    )
    logger.info(f"📄 Relatório salvo em: {report_path}")
    
    # ====================================================
    # RESUMO FINAL
    # ====================================================
    elapsed = (datetime.now() - start_time).total_seconds()
    
    logger.info("\n" + "=" * 70)
    logger.info("✅ PIPELINE CONCLUÍDO COM SUCESSO!")
    logger.info("=" * 70)
    logger.info(f"⏱️  Tempo total: {elapsed:.1f} segundos")
    logger.info(f"🏆 Melhor modelo: {best_model_name.replace('_', ' ').title()}")
    logger.info(f"📊 F1-Score: {evaluator.evaluation_results[best_model_name]['f1_score']:.4f}")
    logger.info(f"📈 ROC-AUC: {evaluator.evaluation_results[best_model_name]['roc_auc']:.4f}")
    logger.info(f"📸 Visualizações: {len(eda_paths) + len(eval_paths)} gráficos gerados")
    logger.info(f"📄 Relatório: {report_path}")
    logger.info("=" * 70)
    
    return {
        "best_model": best_model_name,
        "metrics": evaluator.evaluation_results[best_model_name],
        "report_path": str(report_path),
    }


if __name__ == "__main__":
    results = main()
