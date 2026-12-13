from pathlib import Path

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.dataset import (
    DatasetAnalyzer,
    DatasetCleaner,
    DatasetSplitter,
)
from src.visualization import DatasetPlotter


@pytest.fixture
def plotter(
    analyzer: DatasetAnalyzer,
    tmp_path: Path,
) -> DatasetPlotter:
    return DatasetPlotter(
        analyzer=analyzer,
        output_dir=tmp_path,
    )


@pytest.fixture
def cleaned_data(
    splitter: DatasetSplitter,
) -> pd.DataFrame:
    return DatasetCleaner().clean(dataframe=splitter.X_train)


def test_create_output_directory(
    analyzer: DatasetAnalyzer,
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "figures"

    assert not output_dir.exists()

    DatasetPlotter(
        analyzer=analyzer,
        output_dir=output_dir,
    )

    assert output_dir.is_dir()


def test_plot_numerical_distributions(
    plotter: DatasetPlotter,
    cleaned_data: pd.DataFrame,
) -> None:
    plotter.plot_numerical_distributions(cleaned_data=cleaned_data)

    expected = {
        f"distribution_{column}.png"
        for column in cleaned_data.select_dtypes(include="number").columns
    }

    actual = {path.name for path in plotter.output_dir.glob("*.png")}

    assert actual == expected


def test_plot_all(
    plotter: DatasetPlotter,
    cleaned_data: pd.DataFrame,
) -> None:
    plotter.plot_all(cleaned_data=cleaned_data)

    expected = {
        "class_distribution.png",
        "missing_values.png",
    }

    expected.update(
        f"distribution_{column}.png"
        for column in cleaned_data.select_dtypes(include="number").columns
    )

    actual = {path.name for path in plotter.output_dir.glob("*.png")}

    assert actual == expected


def test_figures_closed(
    plotter: DatasetPlotter,
    cleaned_data: pd.DataFrame,
) -> None:
    before = plt.get_fignums()

    plotter.plot_all(cleaned_data=cleaned_data)

    assert plt.get_fignums() == before
