from typing import Literal, TypedDict

from numpy import str_
from numpy.typing import NDArray
from pandas import Series

type Hyperparameter = int | float | str | bool | None
type ParameterGrid = dict[str, list[Hyperparameter]]
type StatisticType = Literal[
    "accuracy",
    "precision",
    "recall",
    "f1_score",
]


class ModelSummary(TypedDict):
    model: str
    mean_train_score: float
    mean_cv_score: float
    std_cv_score: float
    generalization_gap: float
    mean_train_accuracy: float
    mean_cv_accuracy: float
    std_cv_accuracy: float
    best_params: dict[str, Hyperparameter]


class MetricConfig(TypedDict):
    y_true: Series[str]
    y_pred: NDArray[str_]
    average: Literal["macro"]
    zero_division: Literal[0, 1]
