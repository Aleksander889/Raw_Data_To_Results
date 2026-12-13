from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.config.paths import FIGURES_DIR


class ModelPlotter:
    def __init__(
        self,
        output_dir: Path = FIGURES_DIR,
    ) -> None:
        self.output_dir = output_dir

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def _save_figure(
        self,
        figure: Figure,
        filename: str,
    ) -> None:
        figure.tight_layout()

        figure.savefig(
            self.output_dir / filename,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(figure)

    def plot_model_comparison(
        self,
        summary: pd.DataFrame,
    ) -> None:
        figure, ax = plt.subplots(figsize=(10, 6))

        bars = ax.bar(
            summary["model"].astype(str).to_numpy(),
            summary["mean_cv_score"].to_numpy(),
            yerr=summary["std_cv_score"].to_numpy(),
            capsize=5,
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=5,
        )

        ax.set_title("Model Comparison – Cross-Validation")
        ax.set_xlabel("Classifier")
        ax.set_ylabel("Macro F1-score")
        ax.set_ylim(0, 1.12)

        self._save_figure(
            figure=figure,
            filename="model_comparison.png",
        )

    def plot_train_vs_cv(
        self,
        summary: pd.DataFrame,
    ) -> None:
        figure, ax = plt.subplots(figsize=(10, 6))

        positions = np.arange(len(summary))
        width = 0.35

        train_bars = ax.bar(
            positions - width / 2,
            summary["mean_train_score"].to_numpy(),
            width=width,
            label="Training",
        )

        cv_bars = ax.bar(
            positions + width / 2,
            summary["mean_cv_score"].to_numpy(),
            width=width,
            label="Cross-validation",
        )

        ax.bar_label(
            train_bars,
            fmt="%.3f",
            padding=3,
        )

        ax.bar_label(
            cv_bars,
            fmt="%.3f",
            padding=3,
        )

        ax.set_xticks(
            positions,
            summary["model"].astype(str).tolist(),
        )

        ax.set_title("Training vs. Cross-Validation Performance")
        ax.set_xlabel("Classifier")
        ax.set_ylabel("Macro F1-score")
        ax.set_ylim(0, 1.12)
        ax.legend()

        self._save_figure(
            figure=figure,
            filename="train_vs_cv.png",
        )

    def plot_generalization_gap(
        self,
        summary: pd.DataFrame,
    ) -> None:
        figure, ax = plt.subplots(figsize=(10, 5))

        bars = ax.bar(
            summary["model"].astype(str).to_numpy(),
            summary["generalization_gap"].to_numpy(),
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=3,
        )

        ax.axhline(0, linewidth=1)

        ax.set_title("Generalization Gap")
        ax.set_xlabel("Classifier")
        ax.set_ylabel("Training F1 − Validation F1")
        ax.margins(y=0.2)

        self._save_figure(
            figure=figure,
            filename="generalization_gap.png",
        )

    def plot_preprocessing_experiments(
        self,
        summary: pd.DataFrame,
    ) -> None:
        comparison = summary.pivot(
            index="model",
            columns="experiment",
            values="mean_cv_score",
        )

        comparison = comparison.reindex(
            index=[
                "knn",
                "perceptron",
                "decision_tree",
            ],
            columns=[
                "median_scaled",
                "mean_scaled",
                "median_unscaled",
                "mean_unscaled",
            ],
        )

        figure, ax = plt.subplots(figsize=(12, 7))

        comparison.plot(
            kind="bar",
            ax=ax,
            width=0.8,
            rot=0,
        )

        ax.set_title("Effect of Imputation and Scaling")
        ax.set_xlabel("Classifier")
        ax.set_ylabel("Macro F1-score")
        ax.set_ylim(0, 1.1)
        ax.legend(title="Preprocessing configuration")

        self._save_figure(
            figure=figure,
            filename="preprocessing_experiments.png",
        )

    def plot_confusion_matrix(
        self,
        matrix: pd.DataFrame,
    ) -> None:
        figure, ax = plt.subplots(figsize=(7, 6))

        values = matrix.to_numpy(dtype=int)

        image = ax.imshow(
            values,
            cmap="Blues",
        )

        figure.colorbar(
            image,
            ax=ax,
            label="Number of observations",
        )

        ax.set_xticks(
            np.arange(len(matrix.columns)),
            matrix.columns.astype(str).tolist(),
        )

        ax.set_yticks(
            np.arange(len(matrix.index)),
            matrix.index.astype(str).tolist(),
        )

        threshold = float(values.max()) / 2

        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                count = int(values[row, column])

                ax.text(
                    column,
                    row,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=16,
                    color=("white" if count > threshold else "black"),
                )

        ax.set_title("Confusion Matrix – Independent Test Dataset")
        ax.set_xlabel("Predicted classification")
        ax.set_ylabel("Actual classification")

        self._save_figure(
            figure=figure,
            filename="confusion_matrix.png",
        )

    def plot_evaluation_summary(
        self,
        summary: dict[str, float],
    ) -> None:
        figure, ax = plt.subplots(figsize=(10, 6))

        labels = [name.replace("_", " ").title() for name in summary]

        values = list(summary.values())

        bars = ax.bar(
            labels,
            values,
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=5,
        )

        ax.set_title("Final Model – Test Performance")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.12)

        self._save_figure(
            figure=figure,
            filename="evaluation_summary.png",
        )

    def plot_all(
        self,
        model_summary: pd.DataFrame,
        experiment_summary: pd.DataFrame,
        confusion_matrix: pd.DataFrame,
        evaluation_summary: dict[str, float],
    ) -> None:
        self.plot_model_comparison(model_summary)
        self.plot_train_vs_cv(model_summary)
        self.plot_generalization_gap(model_summary)

        self.plot_preprocessing_experiments(
            experiment_summary,
        )

        self.plot_confusion_matrix(confusion_matrix)

        self.plot_evaluation_summary(
            evaluation_summary,
        )
