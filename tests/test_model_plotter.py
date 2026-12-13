from pathlib import Path

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.models import ModelEvaluator
from src.visualization import ModelPlotter


@pytest.fixture
def plotter(tmp_path: Path) -> ModelPlotter:
    return ModelPlotter(output_dir=tmp_path)


@pytest.fixture
def generated_figures(
    plotter: ModelPlotter,
    model_summary: pd.DataFrame,
    experiment_summary: pd.DataFrame,
    evaluator: ModelEvaluator,
) -> set[str]:
    plotter.plot_all(
        model_summary=model_summary,
        experiment_summary=experiment_summary,
        confusion_matrix=evaluator.get_confusion_matrix(),
        evaluation_summary=evaluator.get_evaluation_summary(),
    )

    return {path.name for path in plotter.output_dir.glob("*.png")}


def test_create_output_directory(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "figures"

    assert not output_dir.exists()

    ModelPlotter(output_dir=output_dir)

    assert output_dir.is_dir()


def test_plot_all(
    generated_figures: set[str],
) -> None:
    expected = {
        "model_comparison.png",
        "train_vs_cv.png",
        "generalization_gap.png",
        "preprocessing_experiments.png",
        "confusion_matrix.png",
        "evaluation_summary.png",
    }

    assert generated_figures == expected


def test_figures_closed(
    plotter: ModelPlotter,
    model_summary: pd.DataFrame,
    experiment_summary: pd.DataFrame,
    evaluator: ModelEvaluator,
) -> None:
    before = plt.get_fignums()

    plotter.plot_all(
        model_summary=model_summary,
        experiment_summary=experiment_summary,
        confusion_matrix=evaluator.get_confusion_matrix(),
        evaluation_summary=evaluator.get_evaluation_summary(),
    )

    assert plt.get_fignums() == before
