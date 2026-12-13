import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import Perceptron
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config.settings import MODEL_REFIT_METRIC, MODEL_SCORING
from src.dataset import DatasetSplitter
from src.models import ModelTrainer


def test_number_of_models(
    trained_models: dict[str, GridSearchCV],
) -> None:
    assert len(trained_models) == 4


def test_model_names(
    trained_models: dict[str, GridSearchCV],
) -> None:
    assert set(trained_models) == {
        "baseline",
        "knn",
        "perceptron",
        "decision_tree",
    }


@pytest.mark.parametrize(
    "model_name, classifier_type",
    [
        ("baseline", DummyClassifier),
        ("knn", KNeighborsClassifier),
        ("perceptron", Perceptron),
        ("decision_tree", DecisionTreeClassifier),
    ],
)
def test_classifier_types(
    trained_models: dict[str, GridSearchCV],
    model_name: str,
    classifier_type: type,
) -> None:
    estimator = trained_models[model_name].best_estimator_

    assert isinstance(estimator, Pipeline)

    assert isinstance(
        estimator.named_steps["classifier"],
        classifier_type,
    )


@pytest.mark.parametrize(
    "model_name",
    ["baseline", "knn", "perceptron", "decision_tree"],
)
def test_pipeline_steps(
    trained_models: dict[str, GridSearchCV],
    model_name: str,
) -> None:
    estimator = trained_models[model_name].best_estimator_

    assert isinstance(estimator, Pipeline)

    assert list(estimator.named_steps) == [
        "preprocessing",
        "classifier",
    ]


def test_cv_configuration(
    trainer: ModelTrainer,
) -> None:
    assert isinstance(trainer.cv, StratifiedKFold)
    assert trainer.cv.get_n_splits() == 2


def test_scoring(
    trained_models: dict[str, GridSearchCV],
) -> None:
    for result in trained_models.values():
        assert result.get_params()["scoring"] == MODEL_SCORING


def test_refit_enabled(
    trained_models: dict[str, GridSearchCV],
) -> None:
    for result in trained_models.values():
        assert result.get_params()["refit"] == MODEL_REFIT_METRIC


def test_train_score_enabled(
    trained_models: dict[str, GridSearchCV],
) -> None:
    for result in trained_models.values():
        assert result.get_params()["return_train_score"] is True


def test_baseline_score(
    trained_models: dict[str, GridSearchCV],
) -> None:
    assert trained_models["baseline"].best_score_ == pytest.approx(1 / 3)


def test_baseline_parameters(
    trained_models: dict[str, GridSearchCV],
) -> None:
    assert trained_models["baseline"].best_params_ == {}


def test_summary_shape(
    model_summary: pd.DataFrame,
) -> None:
    assert model_summary.shape == (4, 9)


def test_summary_columns(
    model_summary: pd.DataFrame,
) -> None:
    assert list(model_summary.columns) == [
        "model",
        "mean_train_score",
        "mean_cv_score",
        "std_cv_score",
        "generalization_gap",
        "mean_train_accuracy",
        "mean_cv_accuracy",
        "std_cv_accuracy",
        "best_params",
    ]


def test_summary_missing_values(
    model_summary: pd.DataFrame,
) -> None:
    assert not model_summary.isna().any().any()


def test_cv_score_range(
    model_summary: pd.DataFrame,
) -> None:
    assert model_summary["mean_cv_score"].between(0, 1).all()


def test_train_score_range(
    model_summary: pd.DataFrame,
) -> None:
    assert model_summary["mean_train_score"].between(0, 1).all()


def test_standard_deviation(
    model_summary: pd.DataFrame,
) -> None:
    assert (model_summary["std_cv_score"] >= 0).all()


def test_generalization_gap(
    model_summary: pd.DataFrame,
) -> None:
    expected = model_summary["mean_train_score"] - model_summary["mean_cv_score"]

    pd.testing.assert_series_equal(
        model_summary["generalization_gap"],
        expected,
        check_names=False,
    )


def test_best_model(
    trainer: ModelTrainer,
    trained_models: dict[str, GridSearchCV],
) -> None:
    best_model = trainer.get_best_model()

    expected = max(
        trained_models.values(),
        key=lambda result: result.best_score_,
    )

    assert isinstance(best_model, Pipeline)
    assert best_model is expected.best_estimator_


def test_summary_before_training(
    splitter: DatasetSplitter,
) -> None:
    untrained = ModelTrainer(
        X_train=splitter.X_train,
        y_train=splitter.y_train,
    )

    with pytest.raises(RuntimeError):
        untrained.get_model_summary()


def test_best_model_before_training(
    splitter: DatasetSplitter,
) -> None:
    untrained = ModelTrainer(
        X_train=splitter.X_train,
        y_train=splitter.y_train,
    )

    with pytest.raises(RuntimeError):
        untrained.get_best_model()


def test_train_accuracy_range(
    model_summary: pd.DataFrame,
) -> None:
    assert model_summary["mean_train_accuracy"].between(0, 1).all()


def test_cv_accuracy_range(
    model_summary: pd.DataFrame,
) -> None:
    assert model_summary["mean_cv_accuracy"].between(0, 1).all()


def test_accuracy_standard_deviation(
    model_summary: pd.DataFrame,
) -> None:
    assert model_summary["std_cv_accuracy"].between(0, 0.5).all()


@pytest.mark.parametrize(
    "model_name",
    ["baseline", "knn", "perceptron", "decision_tree"],
)
def test_accuracy_from_best_configuration(
    trained_models: dict[str, GridSearchCV],
    model_summary: pd.DataFrame,
    model_name: str,
) -> None:
    result = trained_models[model_name]

    expected = float(result.cv_results_["mean_test_accuracy"][result.best_index_])

    actual = model_summary.loc[
        model_summary["model"] == model_name,
        "mean_cv_accuracy",
    ].item()

    assert actual == pytest.approx(expected)
