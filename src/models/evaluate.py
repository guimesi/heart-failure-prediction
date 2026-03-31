"""
Módulo de avaliação de modelos.
Métricas de avaliação, análise de performance e comparação entre modelos.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

from src.config import CONFIG

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Avalia e compara modelos de classificação.
    """
    
    def __init__(self):
        self.evaluation_results = {}
        self.confusion_matrices = {}
        self.roc_data = {}
        self.pr_data = {}
    
    def evaluate_model(
        self,
        model: Any,
        model_name: str,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> dict:
        """
        Avalia um modelo com um conjunto abrangente de métricas.
        
        Returns:
            Dicionário com todas as métricas calculadas
        """
        # Predições
        y_pred = model.predict(X_test)
        
        # Probabilidades (se disponível)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
        else:
            y_prob = y_pred.astype(float)
        
        # Calcular métricas
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "f1_score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob),
        }
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        self.confusion_matrices[model_name] = cm
        
        # ROC Curve data
        fpr, tpr, thresholds = roc_curve(y_test, y_prob)
        self.roc_data[model_name] = {"fpr": fpr, "tpr": tpr, "thresholds": thresholds}
        
        # Precision-Recall Curve data
        precision, recall, pr_thresholds = precision_recall_curve(y_test, y_prob)
        avg_precision = average_precision_score(y_test, y_prob)
        self.pr_data[model_name] = {
            "precision": precision,
            "recall": recall,
            "thresholds": pr_thresholds,
            "avg_precision": avg_precision,
        }
        
        # Classification Report
        report = classification_report(y_test, y_pred, output_dict=True)
        metrics["classification_report"] = report
        
        self.evaluation_results[model_name] = metrics
        
        logger.info(f"\n📊 Avaliação: {model_name}")
        logger.info(f"   Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"   Precision: {metrics['precision']:.4f}")
        logger.info(f"   Recall:    {metrics['recall']:.4f}")
        logger.info(f"   F1-Score:  {metrics['f1_score']:.4f}")
        logger.info(f"   ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        return metrics
    
    def evaluate_all_models(
        self,
        models: Dict[str, Any],
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> pd.DataFrame:
        """
        Avalia todos os modelos e retorna um DataFrame comparativo.
        
        Returns:
            DataFrame com métricas de todos os modelos
        """
        logger.info("=" * 60)
        logger.info("📈 AVALIAÇÃO DE MODELOS")
        logger.info("=" * 60)
        
        all_metrics = []
        
        for name, model in models.items():
            metrics = self.evaluate_model(model, name, X_test, y_test)
            metrics_flat = {
                "model": name,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "roc_auc": metrics["roc_auc"],
            }
            all_metrics.append(metrics_flat)
        
        comparison_df = pd.DataFrame(all_metrics)
        comparison_df = comparison_df.sort_values("f1_score", ascending=False)
        comparison_df = comparison_df.reset_index(drop=True)
        
        logger.info("\n" + "=" * 60)
        logger.info("🏆 RANKING DE MODELOS (por F1-Score)")
        logger.info("=" * 60)
        logger.info(f"\n{comparison_df.to_string(index=False)}")
        
        return comparison_df
    
    def get_best_model_name(self, metric: str = "f1_score") -> str:
        """Retorna o nome do melhor modelo baseado na métrica especificada."""
        if not self.evaluation_results:
            raise ValueError("Nenhum modelo foi avaliado ainda!")
        
        best_name = max(
            self.evaluation_results,
            key=lambda x: self.evaluation_results[x][metric],
        )
        return best_name
