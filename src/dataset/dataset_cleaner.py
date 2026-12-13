from typing import TypeAliasType, get_type_hints

import numpy as np
import pandas as pd
from pandas import Series

from src.schemas.dataset import Numeric, PatientFeatures
from src.utils.type_utils import get_valid_values


class DatasetCleaner:
    @staticmethod
    def _clean_numerical_column(column: Series[str]) -> Series[float]:
        numeric = pd.to_numeric(column, errors="coerce")
        cleaned = numeric.replace([np.inf, -np.inf], np.nan)
        return cleaned.astype(float)

    @staticmethod
    def _clean_categorical_column(
        column: Series[str],
        valid_values: list[str],
    ) -> Series:
        categorical = column.astype(object)
        valid_mask = categorical.isin(values=valid_values)

        return categorical.where(
            cond=valid_mask,
            other=np.nan,
        )

    def clean(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        hints = get_type_hints(PatientFeatures)

        cleaned = dataframe.copy()

        for column in cleaned.columns:
            alias = hints[column]

            if alias is Numeric:
                cleaned[column] = self._clean_numerical_column(column=cleaned[column])

            elif isinstance(alias, TypeAliasType):
                cleaned[column] = self._clean_categorical_column(
                    column=cleaned[column], valid_values=get_valid_values(alias=alias)
                )

            else:
                raise TypeError(f"Unsupported type alias for {column}")
        return cleaned
