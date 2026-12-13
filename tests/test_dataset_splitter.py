import math

import pandas as pd

from src.config.settings import TARGET_COLUMN, TEST_SIZE
from src.dataset import DatasetSplitter


def test_split_dimensions(
    splitter: DatasetSplitter,
    dataframe: pd.DataFrame,
) -> None:
    total_rows = len(dataframe)
    total_features = len(dataframe.columns) - 1

    test_rows = math.ceil(total_rows * TEST_SIZE)
    train_rows = total_rows - test_rows

    assert splitter.X_train.shape == (
        train_rows,
        total_features,
    )

    assert splitter.X_test.shape == (
        test_rows,
        total_features,
    )

    assert splitter.y_train.shape == (train_rows,)
    assert splitter.y_test.shape == (test_rows,)


def test_target_separation(
    splitter: DatasetSplitter,
) -> None:
    assert TARGET_COLUMN not in splitter.X_train.columns
    assert TARGET_COLUMN not in splitter.X_test.columns


def test_index_alignment(
    splitter: DatasetSplitter,
) -> None:
    assert splitter.X_test.index.equals(splitter.y_test.index)

    assert splitter.X_train.index.equals(splitter.y_train.index)


def test_no_index_overlap(
    splitter: DatasetSplitter,
) -> None:
    assert splitter.X_test.index.intersection(splitter.X_train.index).empty

    assert splitter.y_test.index.intersection(splitter.y_train.index).empty


def test_all_observations_preserved(
    splitter: DatasetSplitter,
    dataframe: pd.DataFrame,
) -> None:
    combined = splitter.X_train.index.union(splitter.X_test.index)

    assert combined.sort_values().equals(dataframe.index.sort_values())


def test_stratification(
    splitter: DatasetSplitter,
    dataframe: pd.DataFrame,
) -> None:
    expected = dataframe[TARGET_COLUMN].value_counts(normalize=True)

    train_distribution = splitter.y_train.value_counts(normalize=True)

    test_distribution = splitter.y_test.value_counts(normalize=True)

    pd.testing.assert_series_equal(
        train_distribution.sort_index(),
        expected.sort_index(),
    )

    pd.testing.assert_series_equal(
        test_distribution.sort_index(),
        expected.sort_index(),
    )
