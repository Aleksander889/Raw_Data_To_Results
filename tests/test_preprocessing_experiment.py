import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV

from src.config.experiments import PREPROCESSING_EXPERIMENTS
from src.experiments import PreprocessingExperiment
from src.schemas.experiments import ExperimentSummary


def test_cv_configuration(
    experiment: PreprocessingExperiment,
) -> None:
    assert experiment.cv.get_n_splits() == 2


def test_number_of_experiments(
    experiment_results: list[ExperimentSummary],
    trained_models: dict[str, GridSearchCV],
) -> None:
    expected = (len(trained_models) - 1) * len(PREPROCESSING_EXPERIMENTS)

    assert len(experiment_results) == expected


def test_baseline_excluded(
    experiment_results: list[ExperimentSummary],
) -> None:
    assert all(result["model"] != "baseline" for result in experiment_results)


def test_model_names(
    experiment_results: list[ExperimentSummary],
    trained_models: dict[str, GridSearchCV],
) -> None:
    expected = set(trained_models) - {"baseline"}

    assert {result["model"] for result in experiment_results} == expected


def test_experiment_names(
    experiment_results: list[ExperimentSummary],
) -> None:
    assert {result["experiment"] for result in experiment_results} == set(
        PREPROCESSING_EXPERIMENTS
    )


def test_all_combinations(
    experiment_results: list[ExperimentSummary],
    trained_models: dict[str, GridSearchCV],
) -> None:
    expected = {
        (model, configuration)
        for model in trained_models
        if model != "baseline"
        for configuration in PREPROCESSING_EXPERIMENTS
    }

    actual = {(result["model"], result["experiment"]) for result in experiment_results}

    assert actual == expected


def test_unique_combinations(
    experiment_summary: pd.DataFrame,
) -> None:
    assert not experiment_summary.duplicated(subset=["model", "experiment"]).any()


def test_summary_shape(
    experiment_summary: pd.DataFrame,
    experiment_results: list[ExperimentSummary],
) -> None:
    assert experiment_summary.shape == (
        len(experiment_results),
        8,
    )


def test_summary_columns(
    experiment_summary: pd.DataFrame,
) -> None:
    assert list(experiment_summary.columns) == [
        "model",
        "experiment",
        "imputation_strategy",
        "scaling",
        "mean_train_score",
        "mean_cv_score",
        "std_cv_score",
        "generalization_gap",
    ]


def test_no_missing_values(
    experiment_summary: pd.DataFrame,
) -> None:
    assert not experiment_summary.isna().any().any()


def test_valid_score_range(
    experiment_results: list[ExperimentSummary],
) -> None:
    for result in experiment_results:
        assert 0.0 <= result["mean_train_score"] <= 1.0
        assert 0.0 <= result["mean_cv_score"] <= 1.0
        assert result["std_cv_score"] >= 0.0


def test_finite_scores(
    experiment_results: list[ExperimentSummary],
) -> None:
    for result in experiment_results:
        assert np.isfinite(result["mean_train_score"])
        assert np.isfinite(result["mean_cv_score"])
        assert np.isfinite(result["std_cv_score"])
        assert np.isfinite(result["generalization_gap"])


def test_generalization_gap(
    experiment_results: list[ExperimentSummary],
) -> None:
    for result in experiment_results:
        expected = result["mean_train_score"] - result["mean_cv_score"]

        assert result["generalization_gap"] == pytest.approx(expected)


def test_experiment_configuration(
    experiment_results: list[ExperimentSummary],
) -> None:
    for result in experiment_results:
        config = PREPROCESSING_EXPERIMENTS[result["experiment"]]

        assert result["imputation_strategy"] == config["imputation_strategy"]

        assert result["scaling"] == config["scaling"]


def test_reference_configuration(
    experiment_results: list[ExperimentSummary],
    trained_models: dict[str, GridSearchCV],
) -> None:
    for result in experiment_results:
        if result["experiment"] == "median_scaled":
            expected = trained_models[result["model"]].best_score_

            assert result["mean_cv_score"] == pytest.approx(
                expected,
                abs=1e-6,
            )


def test_original_models_unchanged(
    experiment: PreprocessingExperiment,
    trained_models: dict[str, GridSearchCV],
) -> None:
    original_params = {
        name: result.best_estimator_.get_params()
        for name, result in trained_models.items()
    }

    experiment.run()

    for name, result in trained_models.items():
        assert result.best_estimator_.get_params() == original_params[name]


def test_repeated_execution(
    experiment: PreprocessingExperiment,
) -> None:
    first = experiment.run().copy()
    second = experiment.run()

    assert len(first) == len(second)
    assert first == second


def test_summary_before_execution(
    experiment: PreprocessingExperiment,
) -> None:
    with pytest.raises(RuntimeError):
        experiment.get_experiment_summary()
