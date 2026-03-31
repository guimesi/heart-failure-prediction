# 📊 Relatório Final - Heart Failure Prediction

**Data de execução:** 30/03/2026 22:10:01  
**Dataset:** Hugging Face - mstz/heart_failure  
**Objetivo:** Prever mortalidade por insuficiência cardíaca

---

## 1. Visão Geral do Dataset

| Métrica | Valor |
|---------|-------|
| Total de amostras | 299 |
| Total de features | 13 |
| Linhas duplicadas | 0 |
| Uso de memória | 0.02 MB |

## 2. Comparação de Modelos

| model               |   accuracy |   precision |   recall |   f1_score |   roc_auc |
|:--------------------|-----------:|------------:|---------:|-----------:|----------:|
| random_forest       |     0.8500 |      0.8508 |   0.8500 |     0.8429 |    0.8986 |
| gradient_boosting   |     0.8167 |      0.8133 |   0.8167 |     0.8080 |    0.8254 |
| logistic_regression |     0.8167 |      0.8191 |   0.8167 |     0.8032 |    0.8678 |
| svm                 |     0.8000 |      0.7961 |   0.8000 |     0.7881 |    0.8858 |

## 3. Melhor Modelo

🏆 **Random Forest**

### Hiperparâmetros Otimizados
```
{
  "max_depth": 5,
  "min_samples_split": 2,
  "n_estimators": 300
}
```

## 4. Top 10 Features Mais Importantes

| Rank | Feature | Score |
|------|---------|-------|
| 1 | Days In Study | 0.2690 |
| 2 | Heart Ejection Fraction | 0.1052 |
| 3 | Serum Creatinine Concentration In Blood | 0.1019 |
| 4 | Creatinine Sodium Ratio | 0.1010 |
| 5 | Has Anaemia | 0.0685 |
| 6 | Serum Sodium Concentration In Blood | 0.0442 |
| 7 | Age | 0.0367 |
| 8 | Has Diabetes | 0.0288 |
| 9 | Has High Blood Pressure | 0.0254 |
| 10 | Total Risk Factors | 0.0221 |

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

- O modelo **Random Forest** apresentou o melhor desempenho geral.
- As features mais discriminativas estão relacionadas a indicadores clínicos chave.
- O pipeline é reprodutível e pode ser reexecutado com `python main.py`.

---

*Relatório gerado automaticamente pelo pipeline de Data Science.*
