import csv
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.dataset import DatasetLoader


def test_get_columns(
    dataset: DatasetLoader,
    columns: list[str],
) -> None:
    assert dataset.columns == columns


def test_parse_rows(
    dataset: DatasetLoader,
    data: list[list[str]],
) -> None:
    assert dataset.rows == data


def test_pandas_dataframe(
    dataset: DatasetLoader,
    dataframe: pd.DataFrame,
) -> None:
    assert_frame_equal(
        dataset.pd_dataframe,
        dataframe,
    )


def test_dataframe_shape(
    dataset: DatasetLoader,
    data: list[list[str]],
    columns: list[str],
) -> None:
    assert dataset.pd_dataframe.shape == (
        len(data),
        len(columns),
    )


def test_valid_row_lengths(
    dataset: DatasetLoader,
) -> None:
    assert all(len(row) == len(dataset.columns) for row in dataset.rows)


def test_invalid_data_class() -> None:
    with pytest.raises(
        TypeError,
        match="data_cls must be a dataclass type",
    ):
        DatasetLoader(data_cls=str)


def test_missing_data_marker(
    raw_content: str,
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "missing_marker.txt"

    file_path.write_text(
        raw_content.replace("@data", ""),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Missing @data section",
    ):
        DatasetLoader(file_path=file_path)


@pytest.mark.parametrize("position", [0, 12, 25])
def test_repair_extra_empty_field(
    dataset: DatasetLoader,
    data: list[list[str]],
    position: int,
) -> None:
    original = next(row.copy() for row in data if all(value.strip() for value in row))

    malformed = original.copy()
    malformed.insert(position, "")

    repaired = dataset._repair_row(malformed)

    assert repaired == original
    assert len(repaired) == len(dataset.columns)


@pytest.mark.parametrize("empty_value", [" ", "   ", "\t"])
def test_repair_whitespace_field(
    dataset: DatasetLoader,
    data: list[list[str]],
    empty_value: str,
) -> None:
    original = next(row.copy() for row in data if all(value.strip() for value in row))

    malformed = original.copy()
    malformed.append(empty_value)

    assert dataset._repair_row(malformed) == original


def test_reject_short_row(
    dataset: DatasetLoader,
    data: list[list[str]],
) -> None:
    malformed = data[0][:-1]

    with pytest.raises(ValueError, match="Expected"):
        dataset._repair_row(malformed)


def test_reject_extra_non_empty_field(
    dataset: DatasetLoader,
    data: list[list[str]],
) -> None:
    malformed = next(row.copy() for row in data if all(value.strip() for value in row))

    malformed.append("invalid")

    with pytest.raises(ValueError, match="Expected"):
        dataset._repair_row(malformed)


def test_reject_ambiguous_row(
    dataset: DatasetLoader,
    data: list[list[str]],
) -> None:
    malformed = data[0].copy()

    malformed[0] = ""
    malformed.append("")

    with pytest.raises(ValueError, match="Expected"):
        dataset._repair_row(malformed)


def test_reject_multiple_extra_fields(
    dataset: DatasetLoader,
    data: list[list[str]],
) -> None:
    malformed = data[0].copy()
    malformed.extend(["", ""])

    with pytest.raises(ValueError, match="Expected"):
        dataset._repair_row(malformed)


def test_load_malformed_dataset(
    raw_content: str,
    data: list[list[str]],
    dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    header, _, _ = raw_content.partition("@data")

    rows = [row.copy() for row in data]

    index = next(
        index for index, row in enumerate(rows) if all(value.strip() for value in row)
    )

    rows[index].append("")

    file_path = tmp_path / "malformed_dataset.txt"

    with file_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        file.write(header)
        file.write("@data\n")

        writer = csv.writer(file)
        writer.writerows(rows)

    loader = DatasetLoader(file_path=file_path)

    assert_frame_equal(
        loader.pd_dataframe,
        dataframe,
    )
