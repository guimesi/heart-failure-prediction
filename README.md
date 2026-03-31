# 🫀 Heart Failure Prediction - Projeto de Data Science

Projeto completo de Data Science para predição de mortalidade por insuficiência cardíaca,
utilizando dados do Hugging Face Hub e técnicas de Machine Learning.

## 📁 Estrutura do Projeto

```
python_test/
├── config.yaml              # ⚙️  Configurações centralizadas
├── main.py                  # 🚀 Pipeline principal
├── requirements.txt         # 📦 Dependências
├── README.md                # 📖 Este arquivo
│
├── data/
│   ├── raw/                 # Dados brutos (originais)
│   ├── processed/           # Dados processados (train/test)
│   └── external/            # Dados externos
│
├── src/                     # 📂 Código fonte
│   ├── __init__.py
│   ├── config.py            # Carregamento de configurações
│   │
│   ├── data/                # Módulo de dados
│   │   ├── __init__.py
│   │   ├── load_data.py     # Carregamento (HuggingFace, CSV)
│   │   └── preprocess.py    # Limpeza e pré-processamento
│   │
│   ├── features/            # Módulo de features
│   │   ├── __init__.py
│   │   └── build_features.py # Engenharia de features
│   │
│   ├── models/              # Módulo de modelos
│   │   ├── __init__.py
│   │   ├── train.py         # Treinamento e tuning
│   │   └── evaluate.py      # Avaliação e métricas
│   │
│   └── visualization/       # Módulo de visualização
│       ├── __init__.py
│       └── plots.py         # Gráficos e dashboards
│
├── models/                  # 💾 Modelos treinados (.joblib)
├── reports/
│   ├── figures/             # 📸 Gráficos gerados
│   └── relatorio_final.md   # 📄 Relatório final
└── logs/                    # 📝 Logs de execução
```

## 🚀 Como Executar

### 1. Criar ambiente virtual
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
```

### 2. Instalar dependências
```bash
pip install -r requirements.txt
```

### 3. Executar o pipeline
```bash
python main.py
```

## 📊 Etapas do Pipeline

| # | Etapa | Descrição |
|---|-------|-----------|
| 1 | **Carregamento** | Importa dados do Hugging Face Hub |
| 2 | **EDA** | Análise exploratória com visualizações |
| 3 | **Pré-processamento** | Limpeza, imputação, normalização |
| 4 | **Feature Engineering** | Criação e seleção de features |
| 5 | **Treinamento** | Treina 4 modelos com cross-validation |
| 6 | **Tuning** | GridSearchCV nos top 2 modelos |
| 7 | **Avaliação** | Métricas completas e comparação |
| 8 | **Relatório** | Gera relatório automatizado |

## 🤖 Modelos Implementados

- **Logistic Regression** - Modelo linear de referência
- **Random Forest** - Ensemble bagging
- **Gradient Boosting** - Ensemble boosting
- **SVM** - Support Vector Machine com kernel RBF

## 📈 Métricas de Avaliação

- Accuracy, Precision, Recall, F1-Score
- ROC-AUC
- Matriz de Confusão
- Curvas ROC e Precision-Recall

## 🎨 Visualizações Geradas

O pipeline gera automaticamente 10 visualizações:

1. Distribuição do target
2. Distribuições numéricas por classe
3. Matriz de correlação
4. Boxplots por classe
5. Análise categórica vs target
6. Comparação de modelos
7. Matrizes de confusão
8. Curvas ROC
9. Importância das features
10. Resultados de cross-validation

## 📦 Dataset

**Heart Failure Clinical Records**
- **Fonte:** [Hugging Face - mstz/heart_failure](https://huggingface.co/datasets/mstz/heart_failure)
- **Tipo:** Classificação binária
- **Task:** Prever mortalidade por insuficiência cardíaca
- **Features:** Indicadores clínicos (idade, fração de ejeção, creatinina, etc.)

## ⚙️ Configuração

Todas as configurações são centralizadas no arquivo `config.yaml`:
- Fonte dos dados
- Features numéricas e categóricas
- Hiperparâmetros dos modelos
- Configurações de visualização

## 📝 Licença

Este projeto é distribuído sob a licença MIT.
