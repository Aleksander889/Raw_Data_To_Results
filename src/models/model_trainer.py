import pandas as pd
from pandas import Series
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import Perceptron
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config.hyperparameters import (
    DECISION_TREE_PARAMS,
    KNN_PARAMS,
    PERCEPTRON_PARAMS,
)
from src.config.settings import (
    CV_FOLDS,
    MODEL_REFIT_METRIC,
    MODEL_SCORING,
    RANDOM_STATE,
)
from src.preprocessing.dataset_preprocessor import DatasetPreprocessor
from src.schemas.models import ModelSummary, ParameterGrid


class ModelTrainer:
    def __init__(
        self,
        X_train: pd.DataFrame,
        y_train: Series[str],
    ) -> None:
        self.X_train = X_train
        self.y_train = y_train
        self.preprocessor = DatasetPreprocessor()
        self.cv = StratifiedKFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE,
        )
        self.results: dict[str, GridSearchCV] = {}

    def _build_baseline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocessing", self.preprocessor.build()),
                ("classifier", DummyClassifier(strategy="most_frequent")),
            ]
        )

    def _build_knn(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocessing", self.preprocessor.build()),
                ("classifier", KNeighborsClassifier()),
            ]
        )

    def _build_perceptron(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocessing", self.preprocessor.build()),
                ("classifier", Perceptron(random_state=RANDOM_STATE)),
            ]
        )

    def _build_decision_tree(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocessing", self.preprocessor.build()),
                ("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ]
        )

    def _train_model(
        self,
        pipeline: Pipeline,
        param_grid: ParameterGrid,
    ) -> GridSearchCV:
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=self.cv,
            scoring=MODEL_SCORING,
            return_train_score=True,
            refit=MODEL_REFIT_METRIC,
            n_jobs=-1,
            error_score="raise",
        )
        search.fit(self.X_train, self.y_train)

        return search

    def train(self) -> dict[str, GridSearchCV]:
        self.results = {
            "baseline": self._train_model(
                pipeline=self._build_baseline(),
                param_grid={},
            ),
            "knn": self._train_model(
                pipeline=self._build_knn(),
                param_grid=KNN_PARAMS,
            ),
            "perceptron": self._train_model(
                pipeline=self._build_perceptron(),
                param_grid=PERCEPTRON_PARAMS,
            ),
            "decision_tree": self._train_model(
                self._build_decision_tree(),
                DECISION_TREE_PARAMS,
            ),
        }
        return self.results

    def get_model_summary(self) -> pd.DataFrame:
        if not self.results:
            raise RuntimeError("Models must be trained first")

        summaries: list[ModelSummary] = []

        for model_name, result in self.results.items():
            best_index = result.best_index_
            cv_results = result.cv_results_

            mean_train_score = float(
                cv_results[f"mean_train_{MODEL_REFIT_METRIC}"][best_index]
            )

            mean_cv_score = float(
                cv_results[f"mean_test_{MODEL_REFIT_METRIC}"][best_index]
            )

            std_cv_score = float(
                cv_results[f"std_test_{MODEL_REFIT_METRIC}"][best_index]
            )

            mean_train_accuracy = float(cv_results["mean_train_accuracy"][best_index])

            mean_cv_accuracy = float(cv_results["mean_test_accuracy"][best_index])

            std_cv_accuracy = float(cv_results["std_test_accuracy"][best_index])

            summary: ModelSummary = {
                "model": model_name,
                "mean_train_score": mean_train_score,
                "mean_cv_score": mean_cv_score,
                "std_cv_score": std_cv_score,
                "generalization_gap": mean_train_score - mean_cv_score,
                "mean_train_accuracy": mean_train_accuracy,
                "mean_cv_accuracy": mean_cv_accuracy,
                "std_cv_accuracy": std_cv_accuracy,
                "best_params": result.best_params_,
            }

            summaries.append(summary)

        return pd.DataFrame(summaries)

    def get_best_model(self) -> Pipeline:
        if not self.results:
            raise RuntimeError("Models must be trained first")

        best_results = max(
            self.results.values(),
            key=lambda result: result.best_score_,
        )

        best_estimator = best_results.best_estimator_

        if not isinstance(best_estimator, Pipeline):
            raise TypeError("Expected estimator to be a Pipeline")

        return best_estimator
