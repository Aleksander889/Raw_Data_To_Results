import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.dataset.dataset_cleaner import DatasetCleaner
from src.dataset.dataset_splitter import DatasetSplitter


@pytest.fixture
def cleaner() -> DatasetCleaner:
    return DatasetCleaner()


@pytest.fixture
def raw_data(splitter: DatasetSplitter) -> pd.DataFrame:
    return splitter.X_train.copy()


@pytest.fixture
def cleaned_data(
    cleaner: DatasetCleaner,
    raw_data: pd.DataFrame,
) -> pd.DataFrame:
    return cleaner.clean(dataframe=raw_data)


def test_preserve_shape(
    raw_data: pd.DataFrame,
    cleaned_data: pd.DataFrame,
) -> None:
    assert cleaned_data.shape == raw_data.shape


def test_preserve_index(
    raw_data: pd.DataFrame,
    cleaned_data: pd.DataFrame,
) -> None:
    assert cleaned_data.index.equals(raw_data.index)


def test_preserve_columns(
    raw_data: pd.DataFrame,
    cleaned_data: pd.DataFrame,
) -> None:
    assert cleaned_data.columns.equals(raw_data.columns)


def test_preserve_original_data(
    cleaner: DatasetCleaner,
    raw_data: pd.DataFrame,
) -> None:
    original = raw_data.copy(deep=True)

    cleaner.clean(dataframe=raw_data)

    assert_frame_equal(raw_data, original)


@pytest.mark.parametrize(
    "column",
    [
        "age",
        "bp",
        "bgr",
        "bu",
        "sc",
        "sod",
        "pot",
        "hemo",
        "pcv",
        "wbcc",
        "rbcc",
    ],
)
def test_numerical_dtype(
    cleaned_data: pd.DataFrame,
    column: str,
) -> None:
    assert cleaned_data[column].dtype == np.dtype("float64")


@pytest.mark.parametrize(
    "column",
    [
        "sg",
        "al",
        "su",
        "rbc",
        "pc",
        "pcc",
        "ba",
        "htn",
        "dm",
        "cad",
        "appet",
        "pe",
        "ane",
    ],
)
def test_categorical_dtype(
    cleaned_data: pd.DataFrame,
    column: str,
) -> None:
    assert cleaned_data[column].dtype == np.dtype("object")


def test_missing_values(
    cleaned_data: pd.DataFrame,
    mask_x_train: pd.DataFrame,
) -> None:
    assert_frame_equal(
        cleaned_data.isna(),
        mask_x_train,
    )


@pytest.mark.parametrize(
    "value",
    ["?", "", "invalid", "inf", "-inf", "Infinity", "-Infinity"],
)
def test_invalid_numerical_values(
    cleaner: DatasetCleaner,
    value: str,
) -> None:
    dataframe = pd.DataFrame({"age": [value]})

    cleaned = cleaner.clean(dataframe=dataframe)

    assert pd.isna(cleaned["age"].iloc[0])


@pytest.mark.parametrize(
    "column, value",
    [
        ("rbc", "invalid"),
        ("htn", "maybe"),
        ("appet", "unknown"),
        ("sg", "1.030"),
        ("al", "6"),
        ("su", "-1"),
        ("rbc", "?"),
        ("rbc", ""),
    ],
)
def test_invalid_categorical_values(
    cleaner: DatasetCleaner,
    column: str,
    value: str,
) -> None:
    dataframe = pd.DataFrame({column: [value]})

    cleaned = cleaner.clean(dataframe=dataframe)

    assert pd.isna(cleaned[column].iloc[0])


@pytest.mark.parametrize(
    "value, expected",
    [
        ("48", 48.0),
        ("7", 7.0),
        ("45.5", 45.5),
        ("0", 0.0),
    ],
)
def test_valid_numerical_values(
    cleaner: DatasetCleaner,
    value: str,
    expected: float,
) -> None:
    dataframe = pd.DataFrame({"age": [value]})

    cleaned = cleaner.clean(dataframe=dataframe)

    assert cleaned["age"].iloc[0] == expected


@pytest.mark.parametrize(
    "column, value",
    [
        ("rbc", "normal"),
        ("rbc", "abnormal"),
        ("htn", "yes"),
        ("htn", "no"),
        ("sg", "1.020"),
        ("al", "5"),
        ("su", "0"),
        ("appet", "good"),
    ],
)
def test_valid_categorical_values(
    cleaner: DatasetCleaner,
    column: str,
    value: str,
) -> None:
    dataframe = pd.DataFrame({column: [value]})

    cleaned = cleaner.clean(dataframe=dataframe)

    assert cleaned[column].iloc[0] == value
