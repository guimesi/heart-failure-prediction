"""
Módulo de visualização de dados.
Gera gráficos para EDA, avaliação de modelos e relatórios.
"""

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Backend não-interativo
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Any, Optional

from src.config import CONFIG, PROJECT_ROOT

logger = logging.getLogger(__name__)


class DataVisualizer:
    """
    Gera visualizações para todas as etapas do projeto.
    """
    
    def __init__(self):
        self.figures_dir = PROJECT_ROOT / CONFIG["paths"]["figures"]
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        
        # Configuração global de estilo
        plt.style.use("seaborn-v0_8-darkgrid")
        sns.set_palette(CONFIG["visualization"]["palette"])
        plt.rcParams.update({
            "figure.figsize": CONFIG["visualization"]["figsize"],
            "figure.dpi": CONFIG["visualization"]["dpi"],
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
        })
    
    def _save_figure(self, fig: plt.Figure, filename: str) -> Path:
        """Salva uma figura no diretório de figuras."""
        filepath = self.figures_dir / f"{filename}.{CONFIG['visualization']['save_format']}"
        fig.savefig(filepath, bbox_inches="tight", facecolor="white", edgecolor="none")
        plt.close(fig)
        logger.info(f"📸 Figura salva: {filepath}")
        return filepath
    
    # ========================================
    # EDA - Análise Exploratória
    # ========================================
    
    def plot_target_distribution(self, df: pd.DataFrame, target_col: str) -> Path:
        """Gráfico de distribuição da variável target."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Countplot
        counts = df[target_col].value_counts()
        colors = ["#2ecc71", "#e74c3c"]
        axes[0].bar(counts.index.astype(str), counts.values, color=colors, edgecolor="white", linewidth=1.5)
        axes[0].set_title("Distribuição da Variável Target", fontsize=16, fontweight="bold")
        axes[0].set_xlabel(target_col)
        axes[0].set_ylabel("Contagem")
        
        for i, (val, count) in enumerate(zip(counts.index, counts.values)):
            axes[0].text(i, count + 2, str(count), ha="center", fontsize=14, fontweight="bold")
        
        # Pie chart
        axes[1].pie(
            counts.values,
            labels=["Sobreviveu (0)", "Óbito (1)"],
            autopct="%1.1f%%",
            colors=colors,
            startangle=90,
            explode=(0.05, 0.05),
            textprops={"fontsize": 13},
        )
        axes[1].set_title("Proporção das Classes", fontsize=16, fontweight="bold")
        
        fig.suptitle("Análise da Variável Target", fontsize=18, fontweight="bold", y=1.02)
        fig.tight_layout()
        return self._save_figure(fig, "01_target_distribution")
    
    def plot_numerical_distributions(self, df: pd.DataFrame, target_col: str) -> Path:
        """Histogramas das variáveis numéricas."""
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in num_cols:
            num_cols.remove(target_col)
        
        n_cols = min(3, len(num_cols))
        n_rows = (len(num_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
        axes = axes.flatten() if n_rows * n_cols > 1 else [axes]
        
        for i, col in enumerate(num_cols):
            ax = axes[i]
            for val in df[target_col].unique():
                subset = df[df[target_col] == val][col]
                ax.hist(
                    subset, bins=30, alpha=0.6,
                    label=f"{'Óbito' if val == 1 else 'Vivo'}",
                    edgecolor="white",
                )
            ax.set_title(col.replace("_", " ").title(), fontsize=12, fontweight="bold")
            ax.set_xlabel("")
            ax.legend(fontsize=9)
        
        # Ocultar eixos extras
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        
        fig.suptitle("Distribuição das Variáveis Numéricas por Classe", fontsize=18, fontweight="bold", y=1.01)
        fig.tight_layout()
        return self._save_figure(fig, "02_numerical_distributions")
    
    def plot_correlation_matrix(self, df: pd.DataFrame) -> Path:
        """Mapa de calor da matriz de correlação."""
        num_df = df.select_dtypes(include=[np.number])
        corr = num_df.corr()
        
        fig, ax = plt.subplots(figsize=(14, 12))
        
        mask = np.triu(np.ones_like(corr, dtype=bool))
        
        sns.heatmap(
            corr,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            square=True,
            linewidths=1,
            cbar_kws={"shrink": 0.8},
            ax=ax,
            vmin=-1,
            vmax=1,
        )
        
        ax.set_title("Matriz de Correlação", fontsize=18, fontweight="bold", pad=20)
        fig.tight_layout()
        return self._save_figure(fig, "03_correlation_matrix")
    
    def plot_boxplots(self, df: pd.DataFrame, target_col: str) -> Path:
        """Boxplots das variáveis numéricas por classe."""
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in num_cols:
            num_cols.remove(target_col)
        
        n_cols_grid = min(3, len(num_cols))
        n_rows = (len(num_cols) + n_cols_grid - 1) // n_cols_grid
        
        fig, axes = plt.subplots(n_rows, n_cols_grid, figsize=(6 * n_cols_grid, 5 * n_rows))
        axes = axes.flatten() if n_rows * n_cols_grid > 1 else [axes]
        
        for i, col in enumerate(num_cols):
            ax = axes[i]
            df.boxplot(column=col, by=target_col, ax=ax, patch_artist=True,
                       boxprops=dict(facecolor="#3498db", alpha=0.7),
                       medianprops=dict(color="#e74c3c", linewidth=2))
            ax.set_title(col.replace("_", " ").title(), fontsize=12, fontweight="bold")
            ax.set_xlabel("Classe")
        
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        
        fig.suptitle("Boxplots por Classe Target", fontsize=18, fontweight="bold", y=1.01)
        fig.tight_layout()
        return self._save_figure(fig, "04_boxplots")
    
    def plot_categorical_analysis(self, df: pd.DataFrame, target_col: str) -> Path:
        """Análise das variáveis categóricas em relação ao target."""
        cat_cols = CONFIG["features"]["categorical_features"]
        cat_cols = [c for c in cat_cols if c in df.columns]
        
        if not cat_cols:
            logger.warning("Nenhuma coluna categórica encontrada")
            return None
        
        n_cols_grid = min(3, len(cat_cols))
        n_rows = (len(cat_cols) + n_cols_grid - 1) // n_cols_grid
        
        fig, axes = plt.subplots(n_rows, n_cols_grid, figsize=(6 * n_cols_grid, 5 * n_rows))
        axes = axes.flatten() if n_rows * n_cols_grid > 1 else [axes]
        
        for i, col in enumerate(cat_cols):
            ax = axes[i]
            cross = pd.crosstab(df[col], df[target_col], normalize="index")
            cross.plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"],
                       edgecolor="white", linewidth=1)
            ax.set_title(col.replace("_", " ").title(), fontsize=12, fontweight="bold")
            ax.set_ylabel("Proporção")
            ax.legend(["Vivo", "Óbito"], fontsize=9)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        
        fig.suptitle("Variáveis Categóricas vs Target", fontsize=18, fontweight="bold", y=1.01)
        fig.tight_layout()
        return self._save_figure(fig, "05_categorical_analysis")
    
    # ========================================
    # Avaliação de Modelos
    # ========================================
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame) -> Path:
        """Gráfico comparativo de métricas entre modelos."""
        fig, ax = plt.subplots(figsize=(14, 7))
        
        metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
        x = np.arange(len(comparison_df))
        width = 0.15
        colors = ["#3498db", "#2ecc71", "#e67e22", "#e74c3c", "#9b59b6"]
        
        for i, metric in enumerate(metrics):
            bars = ax.bar(
                x + i * width, comparison_df[metric],
                width, label=metric.replace("_", " ").title(),
                color=colors[i], edgecolor="white", linewidth=0.5,
            )
            # Valores em cima das barras
            for bar, val in zip(bars, comparison_df[metric]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold",
                )
        
        ax.set_xlabel("Modelo", fontsize=14)
        ax.set_ylabel("Score", fontsize=14)
        ax.set_title("Comparação de Modelos - Métricas", fontsize=18, fontweight="bold")
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(
            [m.replace("_", " ").title() for m in comparison_df["model"]],
            fontsize=11,
        )
        ax.legend(fontsize=10, loc="lower right")
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", alpha=0.3)
        
        fig.tight_layout()
        return self._save_figure(fig, "06_model_comparison")
    
    def plot_confusion_matrices(self, confusion_matrices: Dict[str, np.ndarray]) -> Path:
        """Plota confusion matrices de todos os modelos."""
        n_models = len(confusion_matrices)
        n_cols_grid = min(2, n_models)
        n_rows = (n_models + n_cols_grid - 1) // n_cols_grid
        
        fig, axes = plt.subplots(n_rows, n_cols_grid, figsize=(7 * n_cols_grid, 6 * n_rows))
        if n_models == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for i, (name, cm) in enumerate(confusion_matrices.items()):
            ax = axes[i]
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Vivo", "Óbito"],
                yticklabels=["Vivo", "Óbito"],
                ax=ax,
                linewidths=2,
                linecolor="white",
                annot_kws={"size": 16, "weight": "bold"},
            )
            ax.set_title(name.replace("_", " ").title(), fontsize=14, fontweight="bold")
            ax.set_ylabel("Real")
            ax.set_xlabel("Predito")
        
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        
        fig.suptitle("Matrizes de Confusão", fontsize=18, fontweight="bold", y=1.01)
        fig.tight_layout()
        return self._save_figure(fig, "07_confusion_matrices")
    
    def plot_roc_curves(self, roc_data: Dict[str, dict]) -> Path:
        """Plota curvas ROC de todos os modelos."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(roc_data)))
        
        for (name, data), color in zip(roc_data.items(), colors):
            fpr = data["fpr"]
            tpr = data["tpr"]
            ax.plot(
                fpr, tpr,
                label=f"{name.replace('_', ' ').title()}",
                linewidth=2.5,
                color=color,
            )
        
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1, label="Random (AUC=0.5)")
        ax.set_xlabel("False Positive Rate", fontsize=14)
        ax.set_ylabel("True Positive Rate", fontsize=14)
        ax.set_title("Curvas ROC - Comparação de Modelos", fontsize=18, fontweight="bold")
        ax.legend(fontsize=11, loc="lower right")
        ax.grid(alpha=0.3)
        ax.set_xlim([-0.01, 1.01])
        ax.set_ylim([-0.01, 1.01])
        
        fig.tight_layout()
        return self._save_figure(fig, "08_roc_curves")
    
    def plot_feature_importance(self, feature_scores: dict, top_n: int = 15) -> Path:
        """Gráfico de importância das features."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Top N features
        sorted_features = dict(list(feature_scores.items())[:top_n])
        
        names = [n.replace("_", " ").title()[:30] for n in sorted_features.keys()]
        scores = list(sorted_features.values())
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(names)))
        
        bars = ax.barh(range(len(names)), scores, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=11)
        ax.invert_yaxis()
        ax.set_xlabel("Score de Importância", fontsize=14)
        ax.set_title(f"Top {top_n} Features Mais Importantes", fontsize=18, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        
        # Valores nas barras
        for bar, score in zip(bars, scores):
            ax.text(
                bar.get_width() + max(scores) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{score:.4f}",
                va="center", fontsize=10,
            )
        
        fig.tight_layout()
        return self._save_figure(fig, "09_feature_importance")
    
    def plot_learning_summary(self, cv_results: dict) -> Path:
        """Gráfico resumo dos resultados de cross-validation."""
        fig, ax = plt.subplots(figsize=(12, 7))
        
        models = list(cv_results.keys())
        means = [cv_results[m]["cv_mean"] for m in models]
        stds = [cv_results[m]["cv_std"] for m in models]
        
        colors = ["#3498db", "#2ecc71", "#e67e22", "#e74c3c", "#9b59b6"][:len(models)]
        
        bars = ax.bar(
            range(len(models)), means,
            yerr=stds,
            color=colors,
            edgecolor="white",
            linewidth=1.5,
            capsize=8,
            error_kw={"linewidth": 2},
        )
        
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(
            [m.replace("_", " ").title() for m in models],
            fontsize=12,
        )
        ax.set_ylabel("Accuracy (CV)", fontsize=14)
        ax.set_title("Resultados Cross-Validation (5-Fold)", fontsize=18, fontweight="bold")
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.3)
        
        for bar, mean, std in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + std + 0.02,
                f"{mean:.4f}\n±{std:.4f}",
                ha="center", va="bottom", fontsize=11, fontweight="bold",
            )
        
        fig.tight_layout()
        return self._save_figure(fig, "10_cv_results")
    
    def generate_all_eda_plots(self, df: pd.DataFrame, target_col: str) -> List[Path]:
        """Gera todos os gráficos do EDA."""
        logger.info("=" * 60)
        logger.info("🎨 GERANDO VISUALIZAÇÕES DO EDA")
        logger.info("=" * 60)
        
        paths = []
        paths.append(self.plot_target_distribution(df, target_col))
        paths.append(self.plot_numerical_distributions(df, target_col))
        paths.append(self.plot_correlation_matrix(df))
        paths.append(self.plot_boxplots(df, target_col))
        result = self.plot_categorical_analysis(df, target_col)
        if result:
            paths.append(result)
        
        logger.info(f"✅ {len(paths)} visualizações de EDA geradas")
        return paths
    
    def generate_evaluation_plots(
        self,
        comparison_df: pd.DataFrame,
        confusion_matrices: dict,
        roc_data: dict,
        feature_scores: dict,
        cv_results: dict,
    ) -> List[Path]:
        """Gera todos os gráficos de avaliação de modelos."""
        logger.info("=" * 60)
        logger.info("🎨 GERANDO VISUALIZAÇÕES DE AVALIAÇÃO")
        logger.info("=" * 60)
        
        paths = []
        paths.append(self.plot_model_comparison(comparison_df))
        paths.append(self.plot_confusion_matrices(confusion_matrices))
        paths.append(self.plot_roc_curves(roc_data))
        paths.append(self.plot_feature_importance(feature_scores))
        paths.append(self.plot_learning_summary(cv_results))
        
        logger.info(f"✅ {len(paths)} visualizações de avaliação geradas")
        return paths
