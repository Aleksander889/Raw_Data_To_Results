from typing import Literal, TypeAliasType, get_args, get_origin


def get_valid_values(alias: TypeAliasType) -> list[str]:
    values: list[str] = []
    alias_value = alias.__value__

    if get_origin(alias_value) is Literal:
        return [str(value) for value in get_args(alias_value)]

    for arg in get_args(alias_value):
        if get_origin(arg) is Literal:
            values.extend(str(value) for value in get_args(arg))

    return values
