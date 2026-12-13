from typing import Literal, TypedDict

type ImputationStrategy = Literal["mean", "median"]


class PreprocessingConfig(TypedDict):
    imputation_strategy: ImputationStrategy
    scaling: bool


class ExperimentSummary(TypedDict):
    model: str
    experiment: str
    imputation_strategy: ImputationStrategy
    scaling: bool
    mean_train_score: float
    mean_cv_score: float
    std_cv_score: float
    generalization_gap: float
