from typing import Literal, TypeAliasType

import pytest

from src.schemas.dataset import (
    Classification,
    GoodPoor,
    LevelZeroToFive,
    NormalAbnormal,
    Numeric,
    PresentNotPresent,
    UrineSpecificGravitySG,
    YesNo,
)
from src.utils.type_utils import get_valid_values


@pytest.mark.parametrize(
    "alias, expected",
    [
        (Classification, ["ckd", "notckd"]),
        (GoodPoor, ["good", "poor"]),
        (NormalAbnormal, ["normal", "abnormal"]),
        (PresentNotPresent, ["present", "notpresent"]),
        (YesNo, ["yes", "no"]),
        (LevelZeroToFive, ["0", "1", "2", "3", "4", "5"]),
        (
            UrineSpecificGravitySG,
            ["1.005", "1.010", "1.015", "1.020", "1.025"],
        ),
        (Numeric, []),
    ],
)
def test_get_valid_values(
    alias: TypeAliasType,
    expected: list[str],
) -> None:
    assert get_valid_values(alias=alias) == expected


def test_direct_literal() -> None:
    type Example = Literal["a", "b", "c"]

    assert get_valid_values(alias=Example) == ["a", "b", "c"]


def test_optional_literal() -> None:
    type Example = Literal["a", "b"] | None

    assert get_valid_values(alias=Example) == ["a", "b"]


def test_multiple_literals() -> None:
    type Example = Literal["a", "b"] | Literal["c", "d"]  # noqa: PYI030

    assert get_valid_values(alias=Example) == ["a", "b", "c", "d"]


def test_integer_conversion() -> None:
    type Example = Literal[1, 2, 3]

    assert get_valid_values(alias=Example) == ["1", "2", "3"]


def test_mixed_literal_values() -> None:
    type Example = Literal["yes", 1, False]

    assert get_valid_values(alias=Example) == ["yes", "1", "False"]


def test_non_literal_type() -> None:
    type Example = str

    assert get_valid_values(alias=Example) == []


def test_non_literal_union() -> None:
    type Example = int | float | None

    assert get_valid_values(alias=Example) == []


def test_mixed_union() -> None:
    type Example = Literal["a", "b"] | int | None

    assert get_valid_values(alias=Example) == ["a", "b"]


def test_independent_return_values() -> None:
    first = get_valid_values(alias=Classification)
    second = get_valid_values(alias=Classification)

    first.append("invalid")

    assert second == ["ckd", "notckd"]
