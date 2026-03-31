"""
Módulo de pré-processamento de dados.
Limpeza, transformação e preparação dos dados para modelagem.
"""

import logging
import numpy as np
import pandas as pd
from typing import Tuple, List, Optional

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from src.config import CONFIG, RANDOM_STATE, TARGET_COLUMN

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Pipeline de pré-processamento de dados.
    Gerencia todas as transformações de dados de forma reprodutível.
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer_num = SimpleImputer(strategy="median")
        self.imputer_cat = SimpleImputer(strategy="most_frequent")
        self.label_encoders = {}
        self._is_fitted = False
        
    def analyze_data_quality(self, df: pd.DataFrame) -> dict:
        """
        Analisa a qualidade dos dados e retorna um relatório.
        
        Args:
            df: DataFrame para análise
            
        Returns:
            Dicionário com métricas de qualidade
        """
        report = {
            "shape": df.shape,
            "total_cells": df.shape[0] * df.shape[1],
            "missing_values": df.isnull().sum().to_dict(),
            "missing_percentage": (df.isnull().sum() / len(df) * 100).to_dict(),
            "duplicated_rows": df.duplicated().sum(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024**2,
        }
        
        logger.info("📊 Relatório de Qualidade dos Dados:")
        logger.info(f"   Shape: {report['shape']}")
        logger.info(f"   Valores ausentes total: {df.isnull().sum().sum()}")
        logger.info(f"   Linhas duplicadas: {report['duplicated_rows']}")
        logger.info(f"   Uso de memória: {report['memory_usage_mb']:.2f} MB")
        
        return report
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Executa limpeza básica dos dados.
        
        Args:
            df: DataFrame bruto
            
        Returns:
            DataFrame limpo
        """
        df_clean = df.copy()
        
        # 1. Remover duplicatas
        n_duplicates = df_clean.duplicated().sum()
        if n_duplicates > 0:
            df_clean = df_clean.drop_duplicates()
            logger.info(f"🧹 Removidas {n_duplicates} linhas duplicadas")
        
        # 2. Padronizar nomes das colunas (snake_case)
        df_clean.columns = (
            df_clean.columns
            .str.strip()
            .str.lower()
            .str.replace(r'[^\w\s]', '', regex=True)
            .str.replace(r'\s+', '_', regex=True)
        )
        
        logger.info(f"✅ Dados limpos. Shape final: {df_clean.shape}")
        return df_clean
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Trata valores ausentes de acordo com o tipo da coluna."""
        df_filled = df.copy()
        
        # Separar colunas numéricas e categóricas
        num_cols = df_filled.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df_filled.select_dtypes(exclude=[np.number]).columns.tolist()
        
        # Remover target das listas se presente
        target = TARGET_COLUMN
        if target in num_cols:
            num_cols.remove(target)
        if target in cat_cols:
            cat_cols.remove(target)
        
        # Imputar valores numéricos com mediana
        if num_cols and df_filled[num_cols].isnull().any().any():
            if not self._is_fitted:
                df_filled[num_cols] = self.imputer_num.fit_transform(df_filled[num_cols])
            else:
                df_filled[num_cols] = self.imputer_num.transform(df_filled[num_cols])
            logger.info(f"🔧 Imputados valores numéricos (mediana) em {len(num_cols)} colunas")
        
        # Imputar valores categóricos com moda
        if cat_cols and df_filled[cat_cols].isnull().any().any():
            if not self._is_fitted:
                df_filled[cat_cols] = self.imputer_cat.fit_transform(df_filled[cat_cols])
            else:
                df_filled[cat_cols] = self.imputer_cat.transform(df_filled[cat_cols])
            logger.info(f"🔧 Imputados valores categóricos (moda) em {len(cat_cols)} colunas")
        
        return df_filled
    
    def handle_outliers(self, df: pd.DataFrame, method: str = "iqr", threshold: float = 1.5) -> pd.DataFrame:
        """
        Detecta e trata outliers usando o método IQR.
        
        Args:
            df: DataFrame
            method: Método de detecção ('iqr' ou 'zscore')
            threshold: Limiar para detecção
            
        Returns:
            DataFrame com outliers tratados (capped)
        """
        df_clean = df.copy()
        num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remover target
        target = TARGET_COLUMN
        if target in num_cols:
            num_cols.remove(target)
        
        outliers_count = 0
        
        for col in num_cols:
            if method == "iqr":
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - threshold * IQR
                upper = Q3 + threshold * IQR
            elif method == "zscore":
                mean = df_clean[col].mean()
                std = df_clean[col].std()
                lower = mean - threshold * std
                upper = mean + threshold * std
            
            # Capping (winsorização)
            n_outliers = ((df_clean[col] < lower) | (df_clean[col] > upper)).sum()
            outliers_count += n_outliers
            df_clean[col] = df_clean[col].clip(lower=lower, upper=upper)
        
        logger.info(f"📏 Tratados {outliers_count} outliers em {len(num_cols)} colunas (método: {method})")
        return df_clean
    
    def split_data(
        self, 
        df: pd.DataFrame,
        test_size: float = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Divide os dados em treino e teste.
        
        Returns:
            Tupla (X_train, X_test, y_train, y_test)
        """
        if test_size is None:
            test_size = CONFIG["model"]["test_size"]
        
        target = TARGET_COLUMN
        X = df.drop(columns=[target])
        y = df[target]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        
        logger.info(f"✂️ Dados divididos: Train={X_train.shape}, Test={X_test.shape}")
        logger.info(f"   Distribuição target (train): {y_train.value_counts(normalize=True).to_dict()}")
        logger.info(f"   Distribuição target (test):  {y_test.value_counts(normalize=True).to_dict()}")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Normaliza features numéricas usando StandardScaler.
        Fit apenas no treino, transform em ambos.
        """
        num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        
        if not self._is_fitted:
            X_train[num_cols] = self.scaler.fit_transform(X_train[num_cols])
            self._is_fitted = True
        else:
            X_train[num_cols] = self.scaler.transform(X_train[num_cols])
        
        X_test[num_cols] = self.scaler.transform(X_test[num_cols])
        
        logger.info(f"⚖️ Features numéricas normalizadas: {len(num_cols)} colunas")
        return X_train, X_test
    
    def run_pipeline(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Executa o pipeline completo de pré-processamento.
        
        Args:
            df: DataFrame bruto
            
        Returns:
            Tupla (X_train, X_test, y_train, y_test) processados
        """
        logger.info("=" * 60)
        logger.info("🚀 INICIANDO PIPELINE DE PRÉ-PROCESSAMENTO")
        logger.info("=" * 60)
        
        # 1. Análise de qualidade
        self.quality_report = self.analyze_data_quality(df)
        
        # 2. Limpeza
        df_clean = self.clean_data(df)
        
        # 3. Tratar valores ausentes
        df_filled = self.handle_missing_values(df_clean)
        
        # 4. Tratar outliers
        df_no_outliers = self.handle_outliers(df_filled)
        
        # 5. Dividir dados
        X_train, X_test, y_train, y_test = self.split_data(df_no_outliers)
        
        # 6. Normalizar features
        X_train, X_test = self.scale_features(
            X_train.copy(), X_test.copy()
        )
        
        logger.info("=" * 60)
        logger.info("✅ PIPELINE DE PRÉ-PROCESSAMENTO CONCLUÍDO")
        logger.info("=" * 60)
        
        return X_train, X_test, y_train, y_test
