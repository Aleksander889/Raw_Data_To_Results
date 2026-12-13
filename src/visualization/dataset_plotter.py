from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from src.config.paths import FIGURES_DIR
from src.dataset.dataset_analyzer import DatasetAnalyzer


class DatasetPlotter:
    def __init__(
        self,
        analyzer: DatasetAnalyzer,
        output_dir: Path = FIGURES_DIR,
    ) -> None:
        self.analyzer = analyzer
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

    def plot_class_distribution(self) -> None:
        distribution = self.analyzer.class_distribution()

        figure, ax = plt.subplots(figsize=(8, 5))

        bars = ax.bar(
            distribution.index.astype(str),
            distribution.to_numpy(),
        )

        ax.bar_label(bars)

        ax.set_title("Class Distribution – Training Dataset")
        ax.set_xlabel("Classification")
        ax.set_ylabel("Number of observations")

        self._save_figure(
            figure=figure,
            filename="class_distribution.png",
        )

    def plot_missing_values(self) -> None:
        missing = self.analyzer.missing_percentage_per_column().sort_values(
            ascending=True
        )

        figure, ax = plt.subplots(figsize=(10, 8))

        bars = ax.barh(
            missing.index.astype(str),
            missing.to_numpy(),
        )

        ax.bar_label(
            bars,
            fmt="%.1f%%",
            padding=3,
        )

        ax.set_title("Missing Values per Feature")
        ax.set_xlabel("Missing values (%)")
        ax.set_ylabel("Feature")
        ax.set_xlim(
            0,
            max(5.0, float(missing.max()) * 1.2),
        )

        self._save_figure(
            figure=figure,
            filename="missing_values.png",
        )

    def plot_numerical_distributions(
        self,
        cleaned_data: pd.DataFrame,
    ) -> None:
        numerical_data = cleaned_data.select_dtypes(
            include="number",
        )

        for column in numerical_data.columns:
            values = numerical_data[column].dropna()

            figure, ax = plt.subplots(figsize=(8, 5))

            ax.hist(
                values.to_numpy(),
                bins=20,
                edgecolor="black",
            )

            ax.set_title(f"Distribution of {column}")
            ax.set_xlabel(str(column))
            ax.set_ylabel("Frequency")

            self._save_figure(
                figure=figure,
                filename=f"distribution_{column}.png",
            )

    def plot_all(
        self,
        cleaned_data: pd.DataFrame,
    ) -> None:
        self.plot_class_distribution()
        self.plot_missing_values()
        self.plot_numerical_distributions(
            cleaned_data=cleaned_data,
        )
