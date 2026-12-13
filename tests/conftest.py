import csv
import re

import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV

import src.experiments.preprocessing_experiment as experiment_module
import src.models.model_trainer as trainer_module
from src.config.paths import TEST_DATA
from src.config.settings import TARGET_COLUMN
from src.dataset import (
    DatasetAnalyzer,
    DatasetLoader,
    DatasetSplitter,
)
from src.experiments import PreprocessingExperiment
from src.models import ModelEvaluator, ModelTrainer
from src.schemas.experiments import ExperimentSummary
from src.schemas.models import ParameterGrid


@pytest.fixture
def raw_content() -> str:
    return TEST_DATA.read_text(encoding="utf-8")


@pytest.fixture
def data(raw_content: str) -> list[list[str]]:
    _, separator, content = raw_content.partition("@data")

    if not separator:
        raise ValueError("Missing @data section")

    return [
        [value.strip() for value in row]
        for row in csv.reader(content.splitlines())
        if row
    ]


@pytest.fixture
def columns(raw_content: str) -> list[str]:
    attributes = re.findall(
        r"^@attribute\s+'([^']+)'",
        raw_content,
        flags=re.MULTILINE | re.IGNORECASE,
    )

    return [TARGET_COLUMN if column == "class" else column for column in attributes]


@pytest.fixture
def dataframe(
    data: list[list[str]],
    columns: list[str],
) -> pd.DataFrame:
    return pd.DataFrame(
        data=data,
        columns=columns,
    )


@pytest.fixture
def dataset() -> DatasetLoader:
    return DatasetLoader(file_path=TEST_DATA)


@pytest.fixture
def splitter(dataset: DatasetLoader) -> DatasetSplitter:
    return DatasetSplitter(
        dataframe=dataset.pd_dataframe,
        tst_size=0.2,
        rnd_state=42,
    )


@pytest.fixture
def analyzer(splitter: DatasetSplitter) -> DatasetAnalyzer:
    return DatasetAnalyzer(
        X_train=splitter.X_train,
        y_train=splitter.y_train,
    )


@pytest.fixture
def mask_x_train(
    dataframe: pd.DataFrame,
    splitter: DatasetSplitter,
) -> pd.DataFrame:
    X_train = dataframe.loc[splitter.X_train.index].drop(columns=TARGET_COLUMN)

    return X_train.isin(["?", ""]) | X_train.isna()


@pytest.fixture
def model_test_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knn_params: ParameterGrid = {
        "classifier__n_neighbors": [1, 3],
        "classifier__weights": ["uniform", "distance"],
        "classifier__p": [1, 2],
    }

    monkeypatch.setattr(trainer_module, "CV_FOLDS", 2)
    monkeypatch.setattr(trainer_module, "KNN_PARAMS", knn_params)
    monkeypatch.setattr(experiment_module, "CV_FOLDS", 2)


@pytest.fixture
def trainer(
    splitter: DatasetSplitter,
    model_test_config: None,
) -> ModelTrainer:
    return ModelTrainer(
        X_train=splitter.X_train,
        y_train=splitter.y_train,
    )


@pytest.fixture
def trained_models(
    trainer: ModelTrainer,
) -> dict[str, GridSearchCV]:
    return trainer.train()


@pytest.fixture
def model_summary(
    trainer: ModelTrainer,
    trained_models: dict[str, GridSearchCV],
) -> pd.DataFrame:
    return trainer.get_model_summary()


@pytest.fixture
def experiment(
    splitter: DatasetSplitter,
    trained_models: dict[str, GridSearchCV],
) -> PreprocessingExperiment:
    return PreprocessingExperiment(
        X_train=splitter.X_train,
        y_train=splitter.y_train,
        model_results=trained_models,
    )


@pytest.fixture
def experiment_results(
    experiment: PreprocessingExperiment,
) -> list[ExperimentSummary]:
    return experiment.run()


@pytest.fixture
def experiment_summary(
    experiment: PreprocessingExperiment,
    experiment_results: list[ExperimentSummary],
) -> pd.DataFrame:
    return experiment.get_experiment_summary()


@pytest.fixture
def evaluator(
    trainer: ModelTrainer,
    trained_models: dict[str, GridSearchCV],
    splitter: DatasetSplitter,
) -> ModelEvaluator:
    return ModelEvaluator(
        model=trainer.get_best_model(),
        X_test=splitter.X_test,
        y_test=splitter.y_test,
    )
