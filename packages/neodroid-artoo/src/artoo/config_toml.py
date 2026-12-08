"""Typed readers for one ``artoo.toml`` table.

Each config table is a frozen dataclass; this module turns one decoded TOML table
into that dataclass and collects unknown keys and type problems as values
instead of raising. :mod:`artoo.config` owns the station schema and its
cross-field validation; the number predicates are shared by both.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import Field, fields
from typing import Any, TypeGuard, TypeVar, cast

T = TypeVar("T")


def read_section(cls: type[T], table: object, label: str, problems: list[str]) -> T:
    """Build one config dataclass from an optional TOML table, collecting problems."""
    if table is None:
        return cls()
    if not isinstance(table, Mapping):
        problems.append(f"{label} must be a TOML table")
        return cls()
    table_map: Mapping[str, Any] = cast(Mapping[str, Any], table)
    section_fields = fields(cast(Any, cls))
    names = {section_field.name for section_field in section_fields}
    values: dict[str, Any] = {}
    for section_field in section_fields:
        if section_field.name not in table_map:
            continue
        value, problem = _coerce(section_field, table_map[section_field.name], f"{label}.{section_field.name}")
        if problem is not None:
            problems.append(problem)
        else:
            values[section_field.name] = value
    problems.extend(f"unknown key {label}.{key}" for key in sorted(set(table_map) - names))
    return cls(**values)


def is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value: object) -> TypeGuard[int | float]:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def is_positive_finite(value: object) -> bool:
    return is_finite_number(value) and value > 0


def _coerce(section_field: Field[Any], value: object, where: str) -> tuple[Any, str | None]:
    """Check one TOML value against the dataclass field default's type."""
    default = section_field.default
    if default is None:
        return _coerce_optional(section_field, value, where)
    if isinstance(default, bool):
        return (value, None) if isinstance(value, bool) else (None, f"{where} must be a boolean")
    if isinstance(default, int):
        return (value, None) if is_int(value) else (None, f"{where} must be an integer")
    if isinstance(default, float):
        return (float(value), None) if is_finite_number(value) else (None, f"{where} must be a finite number")
    if isinstance(default, str):
        return (value, None) if isinstance(value, str) else (None, f"{where} must be a string")
    if isinstance(default, tuple):
        return _float_tuple(value, len(default), where)
    return value, None


def _coerce_optional(section_field: Field[Any], value: object, where: str) -> tuple[Any, str | None]:
    """A ``None`` default carries its optional type in the annotation, not the value."""
    if section_field.type in ("str | None", "Optional[str]"):
        return (value, None) if isinstance(value, str) else (None, f"{where} must be a string")
    if "tuple[float" in section_field.type or "Tuple[float" in section_field.type:
        return _finite_tuple(value, where)
    return value, None


def _finite_tuple(value: object, where: str) -> tuple[Any, str | None]:
    """Read an optional sequence of finite numbers; the section validates its size."""
    if not isinstance(value, (list, tuple)) or not value:
        return None, f"{where} must be a non-empty array of finite numbers"
    items: list[float] = []
    for item in value:
        if not is_finite_number(item):
            return None, f"{where} must be a non-empty array of finite numbers"
        items.append(float(item))
    return tuple(items), None


def _float_tuple(value: object, size: int, where: str) -> tuple[Any, str | None]:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        return None, f"{where} must be {size} finite numbers"
    items: list[float] = []
    for item in value:
        if not is_finite_number(item):
            return None, f"{where} must be {size} finite numbers"
        items.append(float(item))
    return tuple(items), None
