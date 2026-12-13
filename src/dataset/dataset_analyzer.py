from typing import TypeAliasType, cast, get_type_hints

import numpy as np
import pandas as pd
from pandas import Series

from src.schemas.dataset import Numeric, PatientFeatures
from src.utils.type_utils import get_valid_values


class DatasetAnalyzer:
    def __init__(
        self,
        X_train: pd.DataFrame,
        y_train: Series[str],
    ):
        self.X_train = X_train.copy()
        self.y_train = y_train.copy()

    def _generate_missing_mask(self) -> pd.DataFrame:
        return self.X_train.isin(["?", ""]) | self.X_train.isna()

    def _validate_categorical_column(
        self, column: str, alias: TypeAliasType
    ) -> Series[bool]:
        valid_values = get_valid_values(alias=alias)
        missing = self._generate_missing_mask()[column]
        valid = self.X_train[column].isin(valid_values)

        return ~valid & ~missing

    def _validate_numerical_column(self, column: str) -> Series[bool]:
        missing = self._generate_missing_mask()[column]

        numeric = pd.to_numeric(self.X_train[column], errors="coerce")

        return cast("Series[bool]", ~np.isfinite(numeric) & ~missing)

    def _generate_invalid_mask(self) -> pd.DataFrame:
        hints = get_type_hints(PatientFeatures)

        mask = pd.DataFrame(
            False, index=self.X_train.index, columns=self.X_train.columns
        )

        for column in self.X_train.columns:
            alias = hints[column]

            if alias is Numeric:
                mask[column] = self._validate_numerical_column(column=column)

            elif isinstance(alias, TypeAliasType):
                mask[column] = self._validate_categorical_column(
                    column=column, alias=alias
                )

            else:
                raise TypeError(f"Unsupported type alias for {column}")
        return mask

    def count_missing_values(self) -> int:
        missing_pr_column = self.count_missing_per_column()

        return int(missing_pr_column.sum())

    def count_missing_per_column(self) -> Series[int]:
        mask = self._generate_missing_mask()

        return mask.sum()

    def missing_percentage(self) -> float:
        missing_cells = self.count_missing_values()
        total_cells = self.X_train.size

        if total_cells == 0:
            raise ValueError("Cannot calculate percentage of an empty dataset")

        return (missing_cells / total_cells) * 100

    def missing_percentage_per_column(self) -> Series[float]:
        return (self.count_missing_per_column() / self.X_train.shape[0]) * 100

    def count_duplicates(self) -> int:
        return int(pd.concat([self.X_train, self.y_train], axis=1).duplicated().sum())

    def class_distribution(self) -> Series[int]:
        return self.y_train.value_counts()

    def class_distribution_percentage(self) -> Series[float]:
        return (self.class_distribution() / self.y_train.size) * 100

    def count_invalid_per_column(self) -> Series[int]:
        return self._generate_invalid_mask().sum()

    def count_invalid_values(self) -> int:
        return int(self.count_invalid_per_column().sum())

    def invalid_percentage(self) -> float:
        total_cells = self.X_train.size

        if total_cells == 0:
            raise ValueError("Cannot calculate percentage of an empty dataset")

        return (self.count_invalid_values() / total_cells) * 100

    def descriptive_statistics(self) -> pd.DataFrame:
        hints = get_type_hints(PatientFeatures)

        numerical_columns = [
            column for column in self.X_train.columns if hints[column] is Numeric
        ]

        numerical_data = self.X_train[numerical_columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        numerical_data = numerical_data.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        return cast("pd.DataFrame", numerical_data.describe())
