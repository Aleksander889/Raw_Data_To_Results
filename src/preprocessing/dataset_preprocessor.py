from typing import get_type_hints

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from src.config.settings import TARGET_COLUMN
from src.dataset.dataset_cleaner import DatasetCleaner
from src.schemas.dataset import (
    LevelZeroToFive,
    Numeric,
    PatientFeatures,
    UrineSpecificGravitySG,
)
from src.schemas.experiments import ImputationStrategy
from src.utils.type_utils import get_valid_values


class DatasetPreprocessor:
    def __init__(
        self,
        imputation_strategy: ImputationStrategy = "median",
        scaling: bool = True,
    ) -> None:
        self.imputation_strategy = imputation_strategy
        self.scaling = scaling

        self.hints = get_type_hints(PatientFeatures)
        self.categorized_columns: dict[str, list[str]] = self.get_categorized_columns()

    def get_categorized_columns(self) -> dict[str, list[str]]:
        hints_cpy = self.hints.copy()
        hints_cpy.pop(TARGET_COLUMN)
        num_cols: list[str] = []
        ord_cols: list[str] = []
        nom_cols: list[str] = []
        for key, val in hints_cpy.items():
            if val is Numeric:
                num_cols.append(key)
            elif val is UrineSpecificGravitySG or val is LevelZeroToFive:
                ord_cols.append(key)
            else:
                nom_cols.append(key)
        return {
            "numerical": num_cols,
            "ordinal": ord_cols,
            "nominal": nom_cols,
        }

    def _build_numerical_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy=self.imputation_strategy)),
                ("scaler", StandardScaler() if self.scaling else "passthrough"),
            ]
        )

    def _build_ordinal_pipeline(self) -> Pipeline:
        categories: list[list[str]] = [
            get_valid_values(alias=self.hints[column])
            for column in self.categorized_columns["ordinal"]
        ]
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OrdinalEncoder(categories=categories)),
            ]
        )

    def _build_nominal_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )

    def build(self) -> Pipeline:
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "numerical",
                    self._build_numerical_pipeline(),
                    self.categorized_columns["numerical"],
                ),
                (
                    "ordinal",
                    self._build_ordinal_pipeline(),
                    self.categorized_columns["ordinal"],
                ),
                (
                    "nominal",
                    self._build_nominal_pipeline(),
                    self.categorized_columns["nominal"],
                ),
            ],
            remainder="drop",
        )

        return Pipeline(
            steps=[
                ("cleaner", FunctionTransformer(DatasetCleaner().clean)),
                ("preprocessor", preprocessor),
            ]
        )
