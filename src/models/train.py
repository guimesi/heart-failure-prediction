"""
Módulo de treinamento de modelos.
Treina e compara múltiplos modelos de Machine Learning.
"""

import logging
import time
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, List, Tuple, Any

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, GridSearchCV

from src.config import CONFIG, RANDOM_STATE, PROJECT_ROOT

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Gerencia o treinamento e comparação de múltiplos modelos.
    """
    
    def __init__(self):
        self.models = {}
        self.cv_results = {}
        self.best_model = None
        self.best_model_name = None
        self.training_times = {}
    
    def _get_model_instances(self) -> Dict[str, Any]:
        """Retorna instâncias dos modelos configurados."""
        model_map = {
            "logistic_regression": LogisticRegression(
                max_iter=CONFIG["model"]["hyperparameters"]["logistic_regression"]["max_iter"],
                random_state=RANDOM_STATE,
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "gradient_boosting": GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.1,
                random_state=RANDOM_STATE,
            ),
            "svm": SVC(
                kernel="rbf",
                probability=True,
                random_state=RANDOM_STATE,
            ),
        }
        
        # Filtrar apenas os modelos configurados
        configured_models = CONFIG["model"]["models_to_train"]
        return {k: v for k, v in model_map.items() if k in configured_models}
    
    def _get_param_grids(self) -> Dict[str, dict]:
        """Retorna os grids de hiperparâmetros para cada modelo."""
        hp = CONFIG["model"]["hyperparameters"]
        
        return {
            "logistic_regression": {
                "C": hp["logistic_regression"]["C"],
            },
            "random_forest": {
                "n_estimators": hp["random_forest"]["n_estimators"],
                "max_depth": hp["random_forest"]["max_depth"],
                "min_samples_split": hp["random_forest"]["min_samples_split"],
            },
            "gradient_boosting": {
                "n_estimators": hp["gradient_boosting"]["n_estimators"],
                "learning_rate": hp["gradient_boosting"]["learning_rate"],
                "max_depth": hp["gradient_boosting"]["max_depth"],
            },
            "svm": {
                "C": hp["svm"]["C"],
                "kernel": hp["svm"]["kernel"],
            },
        }
    
    def train_baseline_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> Dict[str, dict]:
        """
        Treina modelos baseline (sem tunagem de hiperparâmetros)
        e avalia com cross-validation.
        
        Returns:
            Dicionário com resultados do CV para cada modelo
        """
        logger.info("=" * 60)
        logger.info("🤖 TREINAMENTO DE MODELOS BASELINE")
        logger.info("=" * 60)
        
        model_instances = self._get_model_instances()
        cv_folds = CONFIG["model"]["cv_folds"]
        
        results = {}
        
        for name, model in model_instances.items():
            logger.info(f"\n📦 Treinando: {name}")
            start_time = time.time()
            
            # Cross-validation
            cv_scores = cross_val_score(
                model, X_train, y_train,
                cv=cv_folds,
                scoring="accuracy",
                n_jobs=-1,
            )
            
            # Treinar no conjunto completo de treino
            model.fit(X_train, y_train)
            
            elapsed = time.time() - start_time
            self.training_times[name] = elapsed
            
            results[name] = {
                "cv_mean": cv_scores.mean(),
                "cv_std": cv_scores.std(),
                "cv_scores": cv_scores.tolist(),
                "training_time": elapsed,
            }
            
            self.models[name] = model
            
            logger.info(f"   Accuracy (CV): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
            logger.info(f"   Tempo: {elapsed:.2f}s")
        
        self.cv_results = results
        return results
    
    def tune_best_model(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        top_n: int = 2,
    ) -> Dict[str, Any]:
        """
        Realiza fine-tuning dos top N modelos usando GridSearchCV.
        
        Args:
            X_train: Features de treino
            y_train: Target de treino
            top_n: Número de modelos para tunar
            
        Returns:
            Resultados do tuning
        """
        logger.info("=" * 60)
        logger.info("🔍 TUNING DE HIPERPARÂMETROS")
        logger.info("=" * 60)
        
        if not self.cv_results:
            raise ValueError("Treine os modelos baseline primeiro!")
        
        # Selecionar top N modelos
        sorted_models = sorted(
            self.cv_results.items(),
            key=lambda x: x[1]["cv_mean"],
            reverse=True,
        )[:top_n]
        
        param_grids = self._get_param_grids()
        model_instances = self._get_model_instances()
        tuning_results = {}
        
        for name, _ in sorted_models:
            logger.info(f"\n🔧 Tunando: {name}")
            
            grid_search = GridSearchCV(
                estimator=model_instances[name],
                param_grid=param_grids[name],
                cv=CONFIG["model"]["cv_folds"],
                scoring="accuracy",
                n_jobs=-1,
                verbose=0,
                refit=True,
            )
            
            start_time = time.time()
            grid_search.fit(X_train, y_train)
            elapsed = time.time() - start_time
            
            tuning_results[name] = {
                "best_params": grid_search.best_params_,
                "best_score": grid_search.best_score_,
                "tuning_time": elapsed,
            }
            
            # Atualizar modelo com o melhor encontrado
            self.models[name] = grid_search.best_estimator_
            
            logger.info(f"   Melhores parâmetros: {grid_search.best_params_}")
            logger.info(f"   Melhor score: {grid_search.best_score_:.4f}")
            logger.info(f"   Tempo de tuning: {elapsed:.2f}s")
        
        # Determinar o melhor modelo geral
        best_name = max(tuning_results, key=lambda x: tuning_results[x]["best_score"])
        self.best_model = self.models[best_name]
        self.best_model_name = best_name
        
        logger.info(f"\n🏆 Melhor modelo: {best_name} (score: {tuning_results[best_name]['best_score']:.4f})")
        
        return tuning_results
    
    def save_models(self, output_dir: str = None) -> None:
        """Salva todos os modelos treinados."""
        if output_dir is None:
            output_dir = PROJECT_ROOT / CONFIG["paths"]["models"]
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for name, model in self.models.items():
            filepath = output_dir / f"{name}.joblib"
            joblib.dump(model, filepath)
            logger.info(f"💾 Modelo salvo: {filepath}")
        
        # Salvar o melhor modelo separadamente
        if self.best_model:
            best_path = output_dir / "best_model.joblib"
            joblib.dump(self.best_model, best_path)
            logger.info(f"🏆 Melhor modelo salvo: {best_path}")
    
    def load_model(self, model_name: str, models_dir: str = None) -> Any:
        """Carrega um modelo salvo."""
        if models_dir is None:
            models_dir = PROJECT_ROOT / CONFIG["paths"]["models"]
        
        filepath = Path(models_dir) / f"{model_name}.joblib"
        model = joblib.load(filepath)
        logger.info(f"📂 Modelo carregado: {filepath}")
        return model
