from typing import get_type_hints

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

import src.dataset.dataset_analyzer as analyzer_module
from src.dataset import DatasetAnalyzer, DatasetSplitter
from src.schemas.dataset import PatientFeatures


@pytest.fixture
def empty_analyzer(
    splitter: DatasetSplitter,
) -> DatasetAnalyzer:
    return DatasetAnalyzer(
        X_train=splitter.X_train.iloc[:0].copy(),
        y_train=splitter.y_train.iloc[:0].copy(),
    )


@pytest.fixture
def invalid_analyzer(
    splitter: DatasetSplitter,
) -> DatasetAnalyzer:
    X_train = splitter.X_train.copy()
    index = X_train.index[0]

    X_train.loc[index, "age"] = "invalid"
    X_train.loc[index, "bp"] = "inf"
    X_train.loc[index, "hemo"] = "-inf"

    X_train.loc[index, "rbc"] = "unknown"
    X_train.loc[index, "al"] = "6"

    X_train.loc[index, "bu"] = "?"
    X_train.loc[index, "htn"] = ""

    return DatasetAnalyzer(
        X_train=X_train,
        y_train=splitter.y_train,
    )


def test_generate_missing_mask(
    analyzer: DatasetAnalyzer,
    mask_x_train: pd.DataFrame,
) -> None:
    assert_frame_equal(
        analyzer._generate_missing_mask(),
        mask_x_train,
    )


def test_count_missing_values(
    analyzer: DatasetAnalyzer,
    mask_x_train: pd.DataFrame,
) -> None:
    expected = int(mask_x_train.sum().sum())

    assert analyzer.count_missing_values() == expected


def test_missing_values_per_column(
    analyzer: DatasetAnalyzer,
    mask_x_train: pd.DataFrame,
) -> None:
    expected = mask_x_train.sum()

    assert_series_equal(
        analyzer.count_missing_per_column(),
        expected,
    )


def test_missing_percentage(
    analyzer: DatasetAnalyzer,
    mask_x_train: pd.DataFrame,
) -> None:
    expected = mask_x_train.sum().sum() / mask_x_train.size * 100

    assert analyzer.missing_percentage() == pytest.approx(expected)


def test_missing_percentage_per_column(
    analyzer: DatasetAnalyzer,
    mask_x_train: pd.DataFrame,
) -> None:
    expected = mask_x_train.sum() / len(mask_x_train) * 100

    assert_series_equal(
        analyzer.missing_percentage_per_column(),
        expected,
    )


def test_class_distribution(
    analyzer: DatasetAnalyzer,
    splitter: DatasetSplitter,
) -> None:
    assert_series_equal(
        analyzer.class_distribution(),
        splitter.y_train.value_counts(),
    )


def test_class_distribution_percentage(
    analyzer: DatasetAnalyzer,
) -> None:
    assert analyzer.class_distribution_percentage().sum() == (pytest.approx(100.0))


def test_duplicate_count(
    analyzer: DatasetAnalyzer,
    splitter: DatasetSplitter,
) -> None:
    combined = pd.concat(
        [splitter.X_train, splitter.y_train],
        axis=1,
    )

    expected = int(combined.duplicated().sum())

    assert analyzer.count_duplicates() == expected


def test_invalid_values(
    analyzer: DatasetAnalyzer,
) -> None:
    assert analyzer.count_invalid_values() == 0


def test_invalid_values_per_column(
    analyzer: DatasetAnalyzer,
) -> None:
    assert (analyzer.count_invalid_per_column() == 0).all()


def test_descriptive_statistics(
    analyzer: DatasetAnalyzer,
) -> None:
    statistics = analyzer.descriptive_statistics()

    assert statistics.shape == (8, 11)

    assert list(statistics.index) == [
        "count",
        "mean",
        "std",
        "min",
        "25%",
        "50%",
        "75%",
        "max",
    ]


def test_detect_invalid_values(
    invalid_analyzer: DatasetAnalyzer,
) -> None:
    assert invalid_analyzer.count_invalid_values() == 5


def test_detect_invalid_values_per_column(
    invalid_analyzer: DatasetAnalyzer,
) -> None:
    expected = pd.Series(
        0,
        index=invalid_analyzer.X_train.columns,
    )

    expected.loc[["age", "bp", "hemo", "rbc", "al"]] = 1

    assert_series_equal(
        invalid_analyzer.count_invalid_per_column(),
        expected,
    )


def test_invalid_percentage(
    invalid_analyzer: DatasetAnalyzer,
) -> None:
    expected = (5 / invalid_analyzer.X_train.size) * 100

    assert invalid_analyzer.invalid_percentage() == pytest.approx(expected)


def test_invalid_percentage_valid_dataset(
    analyzer: DatasetAnalyzer,
) -> None:
    assert analyzer.invalid_percentage() == 0.0


def test_missing_values_not_counted_as_invalid(
    invalid_analyzer: DatasetAnalyzer,
) -> None:
    missing = invalid_analyzer._generate_missing_mask()
    invalid = invalid_analyzer._generate_invalid_mask()

    assert not (missing & invalid).any().any()


def test_missing_percentage_empty_dataset(
    empty_analyzer: DatasetAnalyzer,
) -> None:
    with pytest.raises(
        ValueError,
        match="Cannot calculate percentage of an empty dataset",
    ):
        empty_analyzer.missing_percentage()


def test_invalid_percentage_empty_dataset(
    empty_analyzer: DatasetAnalyzer,
) -> None:
    with pytest.raises(
        ValueError,
        match="Cannot calculate percentage of an empty dataset",
    ):
        empty_analyzer.invalid_percentage()


def test_unsupported_type_alias(
    analyzer: DatasetAnalyzer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_hints = get_type_hints(PatientFeatures)

    original_hints["age"] = str

    monkeypatch.setattr(
        analyzer_module,
        "get_type_hints",
        lambda _: original_hints,
    )

    with pytest.raises(
        TypeError,
        match="Unsupported type alias for age",
    ):
        analyzer.count_invalid_values()


def test_descriptive_statistics_invalid_values(
    invalid_analyzer: DatasetAnalyzer,
) -> None:
    statistics = invalid_analyzer.descriptive_statistics()

    values = statistics.to_numpy(dtype=np.float64)

    assert not np.isinf(values).any()


def test_detect_duplicate(
    splitter: DatasetSplitter,
) -> None:
    X_train = pd.concat(
        [
            splitter.X_train,
            splitter.X_train.iloc[[0]],
        ],
        ignore_index=True,
    )

    y_train = pd.concat(
        [
            splitter.y_train,
            splitter.y_train.iloc[[0]],
        ],
        ignore_index=True,
    )

    analyzer = DatasetAnalyzer(
        X_train=X_train,
        y_train=y_train,
    )

    assert analyzer.count_duplicates() == 1
