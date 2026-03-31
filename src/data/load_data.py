"""
Módulo de carregamento de dados.
Suporta importação via Hugging Face Datasets, Kaggle e arquivos locais.
"""

import logging
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple

from src.config import CONFIG, PROJECT_ROOT, ensure_dirs

logger = logging.getLogger(__name__)


def load_from_huggingface(dataset_name: str, split: str = "train") -> pd.DataFrame:
    """
    Carrega um dataset do Hugging Face Hub.
    
    Args:
        dataset_name: Nome do dataset no Hugging Face Hub (ex: 'mstz/heart_failure')
        split: Split do dataset (train, test, validation)
    
    Returns:
        DataFrame com os dados carregados
    """
    try:
        from datasets import load_dataset
        
        logger.info(f"📥 Carregando dataset '{dataset_name}' do Hugging Face...")
        dataset = load_dataset(dataset_name, split=split)
        df = dataset.to_pandas()
        logger.info(f"✅ Dataset carregado com sucesso! Shape: {df.shape}")
        return df
    except Exception as e:
        logger.error(f"❌ Erro ao carregar dataset do Hugging Face: {e}")
        raise


def load_from_csv(filepath: str, **kwargs) -> pd.DataFrame:
    """
    Carrega dados a partir de um arquivo CSV local.
    
    Args:
        filepath: Caminho para o arquivo CSV
        **kwargs: Argumentos adicionais para pd.read_csv
    
    Returns:
        DataFrame com os dados carregados
    """
    path = Path(filepath)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    
    logger.info(f"📥 Carregando dados de '{path}'...")
    df = pd.read_csv(path, **kwargs)
    logger.info(f"✅ Dados carregados! Shape: {df.shape}")
    return df


def save_raw_data(df: pd.DataFrame, filename: str = "raw_data.csv") -> Path:
    """Salva os dados brutos no diretório raw."""
    ensure_dirs()
    output_path = PROJECT_ROOT / CONFIG["data"]["paths"]["raw"] / filename
    df.to_csv(output_path, index=False)
    logger.info(f"💾 Dados brutos salvos em: {output_path}")
    return output_path


def save_processed_data(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """Salva os dados processados (train/test split)."""
    ensure_dirs()
    processed_dir = PROJECT_ROOT / CONFIG["data"]["paths"]["processed"]
    
    X_train.to_csv(processed_dir / "X_train.csv", index=False)
    X_test.to_csv(processed_dir / "X_test.csv", index=False)
    y_train.to_csv(processed_dir / "y_train.csv", index=False)
    y_test.to_csv(processed_dir / "y_test.csv", index=False)
    
    logger.info(f"💾 Dados processados salvos em: {processed_dir}")


def load_data() -> pd.DataFrame:
    """
    Função principal de carregamento de dados.
    Usa a configuração do config.yaml para determinar a fonte.
    
    Returns:
        DataFrame com os dados brutos
    """
    source = CONFIG["data"]["source"]
    
    if source == "huggingface":
        hf_config = CONFIG["data"]["huggingface"]
        df = load_from_huggingface(
            dataset_name=hf_config["dataset_name"],
            split=hf_config["split"],
        )
    elif source == "local":
        df = load_from_csv(CONFIG["data"]["paths"]["raw"] + "/raw_data.csv")
    else:
        raise ValueError(f"Fonte de dados não suportada: {source}")
    
    # Salvar cópia dos dados brutos
    save_raw_data(df)
    
    return df
