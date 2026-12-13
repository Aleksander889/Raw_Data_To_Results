from typing import get_args

import pandas as pd
from pandas import Series
from sklearn.model_selection import train_test_split

from src.config.settings import RANDOM_STATE, TARGET_COLUMN, TEST_SIZE
from src.schemas.dataset import Classification

type SplitResult = tuple[
    pd.DataFrame,
    pd.DataFrame,
    Series[str],
    Series[str],
]


class DatasetSplitter:
    def __init__(
        self,
        dataframe: pd.DataFrame,
        target_column: str = TARGET_COLUMN,
        tst_size: float = TEST_SIZE,
        rnd_state: int = RANDOM_STATE,
    ) -> None:
        self.X, self.y = self._separate_features_and_target(
            dataframe=dataframe,
            target_column=target_column,
        )
        self.X_train, self.X_test, self.y_train, self.y_test = self._split_dataset(
            tst_size=tst_size,
            rnd_state=rnd_state,
        )

    def _separate_features_and_target(
        self,
        dataframe: pd.DataFrame,
        target_column: str,
    ) -> tuple[pd.DataFrame, Series[str]]:
        X: pd.DataFrame = dataframe.drop(columns=target_column)
        y: Series[str] = dataframe[target_column].str.strip()

        self._validate_target(y=y)

        return X, y

    def _validate_target(self, y: Series[str]) -> None:
        valid_classes = get_args(Classification.__value__)

        mask: Series[bool] = ~y.isin(valid_classes)

        if mask.any():
            invalid_values = y[mask].unique().tolist()

            raise ValueError(f"Invalid target values: {invalid_values}")

    def _split_dataset(
        self,
        tst_size: float,
        rnd_state: int,
    ) -> SplitResult:
        X_train, X_test, y_train, y_test = train_test_split(
            self.X,
            self.y,
            test_size=tst_size,
            random_state=rnd_state,
            stratify=self.y,
        )
        return X_train, X_test, y_train, y_test
