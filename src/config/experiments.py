from src.schemas.experiments import PreprocessingConfig

PREPROCESSING_EXPERIMENTS: dict[str, PreprocessingConfig] = {
    "median_scaled": {
        "imputation_strategy": "median",
        "scaling": True,
    },
    "mean_scaled": {
        "imputation_strategy": "mean",
        "scaling": True,
    },
    "median_unscaled": {
        "imputation_strategy": "median",
        "scaling": False,
    },
    "mean_unscaled": {
        "imputation_strategy": "mean",
        "scaling": False,
    },
}
