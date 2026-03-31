"""
Módulo de engenharia de features.
Criação de novas features e seleção das mais relevantes.
"""

import logging
import numpy as np
import pandas as pd
from typing import List, Tuple

from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    mutual_info_classif,
)

from src.config import CONFIG, TARGET_COLUMN

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Gerencia a criação e seleção de features.
    """
    
    def __init__(self):
        self.selected_features = None
        self.feature_importance = None
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cria features de interação entre variáveis numéricas chave.
        """
        df_feat = df.copy()
        num_cols = df_feat.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remover target se presente
        if TARGET_COLUMN in num_cols:
            num_cols.remove(TARGET_COLUMN)
        
        new_features = 0
        
        # Criar razões entre features numéricas relevantes
        # (apenas para combinações que fazem sentido clinicamente)
        if "age" in df_feat.columns and "ejection_fraction" in df_feat.columns:
            df_feat["age_x_ejection_fraction"] = (
                df_feat["age"] * df_feat["ejection_fraction"]
            )
            new_features += 1
        
        if "serum_creatinine_concentration_in_blood" in df_feat.columns and "serum_sodium_concentration_in_blood" in df_feat.columns:
            # Proporção creatinina/sódio
            df_feat["creatinine_sodium_ratio"] = (
                df_feat["serum_creatinine_concentration_in_blood"] 
                / (df_feat["serum_sodium_concentration_in_blood"] + 1e-8)
            )
            new_features += 1
        
        if "age" in df_feat.columns and "time" in df_feat.columns:
            df_feat["age_time_interaction"] = df_feat["age"] * df_feat["time"]
            new_features += 1
        
        logger.info(f"🔨 Criadas {new_features} features de interação")
        return df_feat
    
    def create_binned_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cria features discretizadas (bins) a partir de variáveis contínuas.
        """
        df_feat = df.copy()
        new_features = 0
        
        if "age" in df_feat.columns:
            df_feat["age_group"] = pd.cut(
                df_feat["age"],
                bins=[0, 40, 55, 65, 75, 100],
                labels=[0, 1, 2, 3, 4],
            ).astype(float)
            new_features += 1
        
        if "ejection_fraction" in df_feat.columns:
            # Fração de ejeção: <30 severo, 30-40 moderado, 40-55 leve, >55 normal
            df_feat["ef_category"] = pd.cut(
                df_feat["ejection_fraction"],
                bins=[0, 30, 40, 55, 100],
                labels=[0, 1, 2, 3],
            ).astype(float)
            new_features += 1
        
        logger.info(f"📊 Criadas {new_features} features discretizadas")
        return df_feat
    
    def create_aggregate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cria features agregadas e estatísticas.
        """
        df_feat = df.copy()
        
        # Contagem de comorbidades (fatores de risco)
        risk_cols = ["has_anaemia", "has_diabetes", "has_high_blood_pressure", "is_smoker"]
        available_risk_cols = [c for c in risk_cols if c in df_feat.columns]
        
        if available_risk_cols:
            df_feat["total_risk_factors"] = df_feat[available_risk_cols].sum(axis=1)
            df_feat["has_multiple_risks"] = (df_feat["total_risk_factors"] >= 2).astype(int)
            logger.info(f"📋 Criadas features de agregação de risco ({len(available_risk_cols)} fatores)")
        
        return df_feat
    
    def select_features(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        method: str = "mutual_info",
        k: int = None,
    ) -> Tuple[pd.DataFrame, dict]:
        """
        Seleciona as K melhores features usando o método especificado.
        
        Args:
            X: Features
            y: Target
            method: 'f_classif' ou 'mutual_info'
            k: Número de features a selecionar (None = todas)
            
        Returns:
            Tupla (X_selecionado, importâncias)
        """
        if k is None:
            k = min(X.shape[1], X.shape[1])  # Manter todas por padrão
        
        if method == "f_classif":
            score_func = f_classif
        elif method == "mutual_info":
            score_func = mutual_info_classif
        else:
            raise ValueError(f"Método não suportado: {method}")
        
        selector = SelectKBest(score_func=score_func, k=k)
        X_selected = selector.fit_transform(X, y)
        
        # Obter scores de importância
        scores = selector.scores_
        feature_scores = dict(zip(X.columns, scores))
        feature_scores = dict(sorted(feature_scores.items(), key=lambda x: x[1], reverse=True))
        
        # Features selecionadas
        mask = selector.get_support()
        selected_cols = X.columns[mask].tolist()
        self.selected_features = selected_cols
        self.feature_importance = feature_scores
        
        logger.info(f"🎯 Selecionadas {k} features de {X.shape[1]} (método: {method})")
        logger.info(f"   Top 5 features: {list(feature_scores.keys())[:5]}")
        
        return pd.DataFrame(X_selected, columns=selected_cols, index=X.index), feature_scores
    
    def run_pipeline(
        self, 
        X_train: pd.DataFrame, 
        X_test: pd.DataFrame,
        y_train: pd.Series,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
        """
        Executa o pipeline completo de feature engineering.
        
        Returns:
            Tupla (X_train_eng, X_test_eng, feature_scores)
        """
        logger.info("=" * 60)
        logger.info("🔧 INICIANDO FEATURE ENGINEERING")
        logger.info("=" * 60)
        
        # 1. Features de interação
        X_train_feat = self.create_interaction_features(X_train)
        X_test_feat = self.create_interaction_features(X_test)
        
        # 2. Features discretizadas
        X_train_feat = self.create_binned_features(X_train_feat)
        X_test_feat = self.create_binned_features(X_test_feat)
        
        # 3. Features agregadas
        X_train_feat = self.create_aggregate_features(X_train_feat)
        X_test_feat = self.create_aggregate_features(X_test_feat)
        
        # 4. Tratar NaN que possam ter surgido
        X_train_feat = X_train_feat.fillna(0)
        X_test_feat = X_test_feat.fillna(0)
        
        # 5. Seleção de features
        X_train_selected, feature_scores = self.select_features(
            X_train_feat, y_train, method="mutual_info"
        )
        
        # Aplicar mesma seleção ao teste
        X_test_selected = X_test_feat[self.selected_features]
        
        logger.info(f"   Features finais: {X_train_selected.shape[1]}")
        logger.info("=" * 60)
        logger.info("✅ FEATURE ENGINEERING CONCLUÍDO")
        logger.info("=" * 60)
        
        return X_train_selected, X_test_selected, feature_scores
