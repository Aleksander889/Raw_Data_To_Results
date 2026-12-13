import csv
from collections.abc import Iterator
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import cast

import pandas as pd

from src.config.paths import DATA_FILE
from src.schemas.dataset import PatientFeatures


class DatasetLoader:
    def __init__(
        self,
        file_path: Path = DATA_FILE,
        data_marker: str = "@data",
        data_cls: type = PatientFeatures,
    ) -> None:
        self.data_cls = data_cls
        self.columns: list[str] = self._get_columns()
        self.rows: list[list[str]] = self._parse_rows(
            file_path=file_path,
            data_marker=data_marker,
        )
        self.pd_dataframe: pd.DataFrame = self._create_dataframe()

    @property
    def data_cls(self) -> type:
        return self._data_cls

    @data_cls.setter
    def data_cls(self, value: type) -> None:
        if not is_dataclass(value):
            raise TypeError("data_cls must be a dataclass type")

        self._data_cls = value

    def _seperate_data(self, data_marker: str, file_path: Path) -> str:
        content = file_path.read_text(encoding="utf-8")
        _, separator, raw_data = content.partition(data_marker)

        if not separator:
            raise ValueError(f"Missing {data_marker} section")
        return raw_data

    def _repair_row(self, row: list[str]) -> list[str]:
        expected_length = len(self.columns)

        if len(row) == expected_length + 1:
            empty_indices = [
                index for index, value in enumerate(row) if not value.strip()
            ]

            if len(empty_indices) == 1:
                row.pop(empty_indices[0])

        if len(row) != expected_length:
            raise ValueError(
                f"Expected {expected_length} columns, got {len(row)}: {row}"
            )

        return row

    def _parse_rows(
        self,
        file_path: Path,
        data_marker: str,
    ) -> list[list[str]]:

        raw_data: str = self._seperate_data(
            data_marker=data_marker,
            file_path=file_path,
        )
        lines: list[str] = raw_data.splitlines()
        reader: Iterator[list[str]] = csv.reader(lines)

        return [self._repair_row(row) for row in reader if row]

    def _get_columns(self) -> list[str]:
        return [field.name for field in fields(self.data_cls)]

    def _create_dataframe(self) -> pd.DataFrame:
        dataframe = pd.DataFrame(
            data=self.rows,
            columns=self.columns,
        )

        normalized = dataframe.apply(lambda column: column.str.strip())

        return cast(pd.DataFrame, normalized)
