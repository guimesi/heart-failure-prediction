"""
Módulo de configuração do projeto.
Carrega configurações do arquivo config.yaml.
"""

import os
import yaml
from pathlib import Path


# Diretório raiz do projeto
PROJECT_ROOT = Path(__file__).parent.parent.resolve()


def load_config(config_path: str = None) -> dict:
    """Carrega as configurações do projeto a partir do arquivo YAML."""
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    return config


def get_path(path_key: str) -> Path:
    """Retorna um caminho absoluto baseado na chave de configuração."""
    config = load_config()
    relative_path = config["paths"].get(path_key, path_key)
    return PROJECT_ROOT / relative_path


def ensure_dirs():
    """Cria todos os diretórios necessários do projeto."""
    dirs_to_create = [
        "data/raw",
        "data/processed",
        "data/external",
        "models",
        "reports",
        "reports/figures",
        "logs",
    ]
    for d in dirs_to_create:
        (PROJECT_ROOT / d).mkdir(parents=True, exist_ok=True)


# Constantes globais
CONFIG = load_config()
RANDOM_STATE = CONFIG["model"]["random_state"]
TARGET_COLUMN = CONFIG["features"]["target_column"]
