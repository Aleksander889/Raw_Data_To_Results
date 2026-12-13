import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pandas import Series
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.schemas.dataset import Classification
from src.schemas.models import MetricConfig, StatisticType
from src.utils.type_utils import get_valid_values


class ModelEvaluator:
    def __init__(
        self,
        model: Pipeline,
        X_test: pd.DataFrame,
        y_test: Series[str],
    ) -> None:
        self.model = model
        self.X_test = X_test
        self.y_test = y_test

        self.labels: list[str] = get_valid_values(alias=Classification)
        self.y_pred: NDArray[np.str_] = self._predict()
        self.config = MetricConfig(
            y_true=self.y_test,
            y_pred=self.y_pred,
            average="macro",
            zero_division=0,
        )

    def _predict(self) -> NDArray[np.str_]:
        return np.asarray(
            self.model.predict(self.X_test),
            dtype=str,
        )

    def get_statistics(self, stat_type: StatisticType) -> float:
        match stat_type:
            case "accuracy":
                return float(
                    accuracy_score(
                        y_true=self.y_test,
                        y_pred=self.y_pred,
                    )
                )
            case "precision":
                return float(precision_score(**self.config))
            case "recall":
                return float(recall_score(**self.config))
            case "f1_score":
                return float(f1_score(**self.config))
            case _:
                raise ValueError(f"Invalid statistic type: {stat_type}")

    def get_evaluation_summary(self) -> dict[str, float]:
        return {
            "accuracy": self.get_statistics("accuracy"),
            "macro_precision": self.get_statistics("precision"),
            "macro_recall": self.get_statistics("recall"),
            "macro_f1": self.get_statistics("f1_score"),
        }

    def get_confusion_matrix(self) -> pd.DataFrame:
        matrix = confusion_matrix(
            y_true=self.y_test,
            y_pred=self.y_pred,
            labels=self.labels,
        )

        return pd.DataFrame(
            data=matrix,
            index=pd.Index(self.labels, name="Actual"),
            columns=pd.Index(self.labels, name="Predicted"),
        )

    def get_classification_report(self) -> str:
        report = classification_report(
            y_true=self.y_test,
            y_pred=self.y_pred,
            labels=self.labels,
            zero_division=0,
            digits=4,
            output_dict=False,
        )

        if not isinstance(report, str):
            raise TypeError("Expected classification report as string")

        return report

    def get_misclassified_observations(self) -> pd.DataFrame:
        predictions: Series[str] = pd.Series(
            data=self.y_pred,
            index=self.y_test.index,
            name="predicted",
        )

        mask = self.y_test != predictions

        misclassified = self.X_test.loc[mask].copy()

        misclassified["actual"] = self.y_test.loc[mask]
        misclassified["predicted"] = predictions.loc[mask]

        return misclassified
