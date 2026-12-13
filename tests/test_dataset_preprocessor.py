import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from src.dataset.dataset_splitter import DatasetSplitter
from src.preprocessing.dataset_preprocessor import DatasetPreprocessor
from src.schemas.experiments import ImputationStrategy


@pytest.fixture
def preprocessor() -> DatasetPreprocessor:
    return DatasetPreprocessor()


@pytest.fixture
def raw_data(splitter: DatasetSplitter) -> pd.DataFrame:
    return splitter.X_train.copy()


@pytest.fixture
def pipeline(preprocessor: DatasetPreprocessor) -> Pipeline:
    return preprocessor.build()


@pytest.fixture
def transformed_data(
    pipeline: Pipeline,
    raw_data: pd.DataFrame,
) -> NDArray[np.float64]:
    return np.asarray(
        pipeline.fit_transform(raw_data),
        dtype=np.float64,
    )


def test_numerical_columns(
    preprocessor: DatasetPreprocessor,
) -> None:
    assert preprocessor.categorized_columns["numerical"] == [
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
    ]


def test_ordinal_columns(
    preprocessor: DatasetPreprocessor,
) -> None:
    assert preprocessor.categorized_columns["ordinal"] == [
        "sg",
        "al",
        "su",
    ]


def test_nominal_columns(
    preprocessor: DatasetPreprocessor,
) -> None:
    assert preprocessor.categorized_columns["nominal"] == [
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
    ]


def test_target_excluded(
    preprocessor: DatasetPreprocessor,
) -> None:
    for columns in preprocessor.categorized_columns.values():
        assert "cls" not in columns


def test_feature_count(
    preprocessor: DatasetPreprocessor,
) -> None:
    assert (
        sum(len(columns) for columns in preprocessor.categorized_columns.values()) == 24
    )


def test_build_pipeline(pipeline: Pipeline) -> None:
    assert isinstance(pipeline, Pipeline)


def test_pipeline_steps(pipeline: Pipeline) -> None:
    assert list(pipeline.named_steps) == [
        "cleaner",
        "preprocessor",
    ]


def test_default_configuration(
    preprocessor: DatasetPreprocessor,
) -> None:
    assert preprocessor.imputation_strategy == "median"
    assert preprocessor.scaling is True


def test_preserve_row_count(
    raw_data: pd.DataFrame,
    transformed_data: NDArray[np.float64],
) -> None:
    assert transformed_data.shape[0] == len(raw_data)


def test_transformed_dimensions(
    transformed_data: NDArray[np.float64],
) -> None:
    assert transformed_data.ndim == 2


def test_no_missing_values(
    transformed_data: NDArray[np.float64],
) -> None:
    assert not np.isnan(transformed_data).any()


def test_no_infinite_values(
    transformed_data: NDArray[np.float64],
) -> None:
    assert np.isfinite(transformed_data).all()


def test_transformed_dtype(
    transformed_data: NDArray[np.float64],
) -> None:
    assert transformed_data.dtype == np.dtype("float64")


def test_standardization(
    transformed_data: NDArray[np.float64],
) -> None:
    numerical_data = transformed_data[:, :11]

    np.testing.assert_allclose(
        numerical_data.mean(axis=0),
        0.0,
        atol=1e-8,
    )


def test_preserve_original_data(
    pipeline: Pipeline,
    raw_data: pd.DataFrame,
) -> None:
    original = raw_data.copy(deep=True)

    pipeline.fit_transform(raw_data)

    pd.testing.assert_frame_equal(raw_data, original)


@pytest.mark.parametrize(
    "strategy, scaling",
    [
        ("median", True),
        ("mean", True),
        ("median", False),
        ("mean", False),
    ],
)
def test_preprocessing_configurations(
    raw_data: pd.DataFrame,
    strategy: ImputationStrategy,
    scaling: bool,
) -> None:
    preprocessor = DatasetPreprocessor(
        imputation_strategy=strategy,
        scaling=scaling,
    )

    pipeline = preprocessor.build()

    transformed = np.asarray(
        pipeline.fit_transform(raw_data),
        dtype=np.float64,
    )

    assert transformed.shape[0] == len(raw_data)
    assert np.isfinite(transformed).all()


def test_transform_consistency(
    pipeline: Pipeline,
    raw_data: pd.DataFrame,
) -> None:
    fitted = pipeline.fit_transform(raw_data)
    transformed = pipeline.transform(raw_data)

    np.testing.assert_allclose(fitted, transformed)


def test_transform_test_data(
    pipeline: Pipeline,
    splitter: DatasetSplitter,
) -> None:
    train_data = np.asarray(
        pipeline.fit_transform(splitter.X_train),
        dtype=np.float64,
    )

    test_data = np.asarray(
        pipeline.transform(splitter.X_test),
        dtype=np.float64,
    )

    assert test_data.shape[0] == len(splitter.X_test)
    assert test_data.shape[1] == train_data.shape[1]
    assert np.isfinite(test_data).all()
