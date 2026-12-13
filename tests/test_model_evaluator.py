import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config.settings import TARGET_COLUMN
from src.dataset import DatasetSplitter
from src.models import ModelEvaluator
from src.schemas.models import StatisticType


def test_prediction_count(
    evaluator: ModelEvaluator,
    splitter: DatasetSplitter,
) -> None:
    assert len(evaluator.y_pred) == len(splitter.y_test)


def test_prediction_dimensions(
    evaluator: ModelEvaluator,
) -> None:
    assert evaluator.y_pred.ndim == 1


def test_prediction_dtype(
    evaluator: ModelEvaluator,
) -> None:
    assert np.issubdtype(
        evaluator.y_pred.dtype,
        np.str_,
    )


def test_prediction_labels(
    evaluator: ModelEvaluator,
    dataframe: pd.DataFrame,
) -> None:
    valid_labels = set(dataframe[TARGET_COLUMN])

    assert set(evaluator.y_pred).issubset(valid_labels)


def test_evaluator_labels(
    evaluator: ModelEvaluator,
    dataframe: pd.DataFrame,
) -> None:
    assert set(evaluator.labels) == set(dataframe[TARGET_COLUMN])


def test_predictions(
    evaluator: ModelEvaluator,
) -> None:
    expected = evaluator.model.predict(evaluator.X_test)

    np.testing.assert_array_equal(
        evaluator.y_pred,
        expected,
    )


def test_accuracy(
    evaluator: ModelEvaluator,
) -> None:
    expected = accuracy_score(
        y_true=evaluator.y_test,
        y_pred=evaluator.y_pred,
    )

    assert evaluator.get_statistics("accuracy") == pytest.approx(expected)


def test_precision(
    evaluator: ModelEvaluator,
) -> None:
    expected = precision_score(
        y_true=evaluator.y_test,
        y_pred=evaluator.y_pred,
        average="macro",
        zero_division=0,
    )

    assert evaluator.get_statistics("precision") == pytest.approx(expected)


def test_recall(
    evaluator: ModelEvaluator,
) -> None:
    expected = recall_score(
        y_true=evaluator.y_test,
        y_pred=evaluator.y_pred,
        average="macro",
        zero_division=0,
    )

    assert evaluator.get_statistics("recall") == pytest.approx(expected)


def test_f1_score(
    evaluator: ModelEvaluator,
) -> None:
    expected = f1_score(
        y_true=evaluator.y_test,
        y_pred=evaluator.y_pred,
        average="macro",
        zero_division=0,
    )

    assert evaluator.get_statistics("f1_score") == pytest.approx(expected)


@pytest.mark.parametrize(
    "stat_type",
    [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
    ],
)
def test_statistic_range(
    evaluator: ModelEvaluator,
    stat_type: StatisticType,
) -> None:
    assert 0.0 <= evaluator.get_statistics(stat_type) <= 1.0


def test_evaluation_summary_keys(
    evaluator: ModelEvaluator,
) -> None:
    assert set(evaluator.get_evaluation_summary()) == {
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    }


def test_evaluation_summary_values(
    evaluator: ModelEvaluator,
) -> None:
    expected = {
        "accuracy": evaluator.get_statistics("accuracy"),
        "macro_precision": evaluator.get_statistics("precision"),
        "macro_recall": evaluator.get_statistics("recall"),
        "macro_f1": evaluator.get_statistics("f1_score"),
    }

    assert evaluator.get_evaluation_summary() == expected


def test_confusion_matrix(
    evaluator: ModelEvaluator,
) -> None:
    expected = confusion_matrix(
        y_true=evaluator.y_test,
        y_pred=evaluator.y_pred,
        labels=evaluator.labels,
    )

    np.testing.assert_array_equal(
        evaluator.get_confusion_matrix().to_numpy(),
        expected,
    )


def test_confusion_matrix_shape(
    evaluator: ModelEvaluator,
) -> None:
    number_of_classes = len(evaluator.labels)

    assert evaluator.get_confusion_matrix().shape == (
        number_of_classes,
        number_of_classes,
    )


def test_confusion_matrix_labels(
    evaluator: ModelEvaluator,
) -> None:
    matrix = evaluator.get_confusion_matrix()

    assert matrix.index.tolist() == evaluator.labels
    assert matrix.columns.tolist() == evaluator.labels

    assert matrix.index.name == "Actual"
    assert matrix.columns.name == "Predicted"


def test_confusion_matrix_total(
    evaluator: ModelEvaluator,
) -> None:
    matrix = evaluator.get_confusion_matrix()

    assert matrix.to_numpy().sum() == len(evaluator.y_test)


def test_confusion_matrix_accuracy(
    evaluator: ModelEvaluator,
) -> None:
    matrix = evaluator.get_confusion_matrix().to_numpy()

    expected = np.trace(matrix) / matrix.sum()

    assert evaluator.get_statistics("accuracy") == pytest.approx(expected)


def test_classification_report(
    evaluator: ModelEvaluator,
) -> None:
    expected = classification_report(
        y_true=evaluator.y_test,
        y_pred=evaluator.y_pred,
        labels=evaluator.labels,
        zero_division=0,
        digits=4,
        output_dict=False,
    )

    assert evaluator.get_classification_report() == expected


def test_classification_report_type(
    evaluator: ModelEvaluator,
) -> None:
    assert isinstance(
        evaluator.get_classification_report(),
        str,
    )


def test_misclassified_count(
    evaluator: ModelEvaluator,
) -> None:
    expected = np.count_nonzero(evaluator.y_test.to_numpy() != evaluator.y_pred)

    assert len(evaluator.get_misclassified_observations()) == expected


def test_misclassified_columns(
    evaluator: ModelEvaluator,
) -> None:
    expected = [
        *evaluator.X_test.columns,
        "actual",
        "predicted",
    ]

    assert list(evaluator.get_misclassified_observations().columns) == expected


def test_misclassified_labels(
    evaluator: ModelEvaluator,
) -> None:
    observations = evaluator.get_misclassified_observations()

    assert (observations["actual"] != observations["predicted"]).all()


def test_misclassified_indices(
    evaluator: ModelEvaluator,
) -> None:
    mask = evaluator.y_test.to_numpy() != evaluator.y_pred

    expected = evaluator.y_test.index[mask]

    assert evaluator.get_misclassified_observations().index.equals(expected)


def test_misclassified_original_features(
    evaluator: ModelEvaluator,
) -> None:
    observations = evaluator.get_misclassified_observations()

    expected = evaluator.X_test.loc[observations.index]

    actual = observations.drop(columns=["actual", "predicted"])

    pd.testing.assert_frame_equal(actual, expected)


def test_original_data_unchanged(
    evaluator: ModelEvaluator,
) -> None:
    original = evaluator.X_test.copy(deep=True)

    evaluator.get_misclassified_observations()

    pd.testing.assert_frame_equal(
        evaluator.X_test,
        original,
    )
