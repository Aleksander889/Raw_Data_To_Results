from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pandas import Series
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config.experiments import PREPROCESSING_EXPERIMENTS
from src.config.settings import CV_FOLDS, RANDOM_STATE, SCORING
from src.preprocessing.dataset_preprocessor import DatasetPreprocessor
from src.schemas.experiments import ExperimentSummary, PreprocessingConfig


class PreprocessingExperiment:
    def __init__(
        self,
        X_train: pd.DataFrame,
        y_train: Series[str],
        model_results: dict[str, GridSearchCV],
    ) -> None:
        self.X_train = X_train
        self.y_train = y_train
        self.model_results = model_results

        self.cv = StratifiedKFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE,
        )
        self.results: list[ExperimentSummary] = []

    def _build_experiment_pipeline(
        self,
        model_result: GridSearchCV,
        config: PreprocessingConfig,
    ) -> Pipeline:

        estimator = model_result.best_estimator_

        if not isinstance(estimator, Pipeline):
            raise TypeError("Expected estimator to be a Pipeline")

        pipeline = cast(Pipeline, clone(estimator=estimator))

        preprocessor = DatasetPreprocessor(
            imputation_strategy=config["imputation_strategy"],
            scaling=config["scaling"],
        )

        pipeline.set_params(
            preprocessing=preprocessor.build(),
        )

        return pipeline

    def _run_experiment(
        self,
        model_name: str,
        experiment_name: str,
        model_result: GridSearchCV,
        config: PreprocessingConfig,
    ) -> ExperimentSummary:
        pipeline = self._build_experiment_pipeline(
            model_result=model_result,
            config=config,
        )

        scores: dict[str, NDArray[np.float64]] = cross_validate(
            estimator=pipeline,
            X=self.X_train,
            y=self.y_train,
            cv=self.cv,
            scoring=SCORING,
            return_train_score=True,
            n_jobs=-1,
            error_score="raise",
        )

        mean_train_score: float = float(scores["train_score"].mean())
        mean_cv_score: float = float(scores["test_score"].mean())
        std_cv_score: float = float(scores["test_score"].std())

        return {
            "model": model_name,
            "experiment": experiment_name,
            "imputation_strategy": config["imputation_strategy"],
            "scaling": config["scaling"],
            "mean_train_score": mean_train_score,
            "mean_cv_score": mean_cv_score,
            "std_cv_score": std_cv_score,
            "generalization_gap": mean_train_score - mean_cv_score,
        }

    def run(self) -> list[ExperimentSummary]:
        self.results.clear()

        for model_name, model_result in self.model_results.items():
            if model_name == "baseline":
                continue

            for experiment_name, config in PREPROCESSING_EXPERIMENTS.items():
                result: ExperimentSummary = self._run_experiment(
                    model_name=model_name,
                    experiment_name=experiment_name,
                    model_result=model_result,
                    config=config,
                )

                self.results.append(result)

        return self.results

    def get_experiment_summary(self) -> pd.DataFrame:
        if not self.results:
            raise RuntimeError("Experiments must be completed first")

        return pd.DataFrame(self.results)
