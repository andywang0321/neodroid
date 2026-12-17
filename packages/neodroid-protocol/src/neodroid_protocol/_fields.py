"""Low-level field readers for manifest parsing (internal)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .types import ActionModeSpec, CameraSpec, RecordingSpec, ValueSpec


def _get(data: Mapping[str, Any], key: str, label: str) -> Any:
    if key not in data:
        raise ValueError(f"manifest is missing field {label!r}")
    return data[key]


def _require_mapping(data: Mapping[str, Any], key: str, label: str = "") -> Mapping[str, Any]:
    field = label or key
    value = _get(data, key, field)
    if not isinstance(value, Mapping):
        raise ValueError(f"manifest field {field!r} must be a JSON object")
    return value


def _require_str(data: Mapping[str, Any], key: str, label: str = "") -> str:
    field = label or key
    value = _get(data, key, field)
    if not isinstance(value, str):
        raise ValueError(f"manifest field {field!r} must be a JSON string")
    return value


def _require_number(data: Mapping[str, Any], key: str, label: str = "") -> float:
    field = label or key
    value = _get(data, key, field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"manifest field {field!r} must be a JSON number")
    return float(value)


def _require_int(data: Mapping[str, Any], key: str, label: str = "") -> int:
    field = label or key
    value = _get(data, key, field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"manifest field {field!r} must be a JSON integer")
    return value


def _require_str_tuple(data: Mapping[str, Any], key: str, label: str = "") -> tuple[str, ...]:
    field = label or key
    value = _get(data, key, field)
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"manifest field {field!r} must be a JSON array of strings")
    return tuple(value)


def _require_shape(data: Mapping[str, Any], key: str, label: str = "") -> tuple[int, ...]:
    field = label or key
    value = _get(data, key, field)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"manifest field {field!r} must be a JSON array of integers")
    if not all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        raise ValueError(f"manifest field {field!r} must be a JSON array of integers")
    return tuple(value)


def _require_value_spec(raw: Any, label: str) -> ValueSpec:
    if not isinstance(raw, Mapping):
        raise ValueError(f"manifest field {label!r} must be a JSON object")
    return ValueSpec(
        shape=_require_shape(raw, "shape", f"{label}.shape"),
        dtype=_require_str(raw, "dtype", f"{label}.dtype"),
    )


def _require_float_tuple(raw: Any, label: str) -> tuple[float, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"manifest field {label!r} must be a JSON array of numbers")
    if not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in raw):
        raise ValueError(f"manifest field {label!r} must be a JSON array of numbers")
    return tuple(float(item) for item in raw)


def _mode_from_dict(raw: Any, label: str) -> ActionModeSpec:
    if not isinstance(raw, Mapping):
        raise ValueError(f"manifest field {label!r} must be a JSON object")
    return ActionModeSpec(
        shape=_require_shape(raw, "shape", f"{label}.shape"),
        dtype=_require_str(raw, "dtype", f"{label}.dtype"),
        names=_require_str_tuple(raw, "names", f"{label}.names"),
        frame=_require_str(raw, "frame", f"{label}.frame"),
        normalization=_require_str(raw, "normalization", f"{label}.normalization"),
        scales=_require_float_tuple(_get(raw, "scales", f"{label}.scales"), f"{label}.scales"),
    )


def _modes_from_dicts(raw: Mapping[str, Any], label: str) -> dict[str, ActionModeSpec]:
    modes: dict[str, ActionModeSpec] = {}
    for key, item in raw.items():
        if not isinstance(key, str):
            raise ValueError(f"manifest field {label!r} has a non-string key")
        modes[key] = _mode_from_dict(item, f"{label}.{key}")
    return modes


def _recording_from_dict(raw: Mapping[str, Any]) -> RecordingSpec:
    return RecordingSpec(
        formats=_require_str_tuple(raw, "formats", "recording.formats"),
        datasets_port=_require_int(raw, "datasets_port", "recording.datasets_port"),
    )


def _require_camera(raw: Any, label: str) -> CameraSpec:
    if not isinstance(raw, Mapping):
        raise ValueError(f"manifest field {label!r} must be a JSON object")
    return CameraSpec(
        width=_require_int(raw, "width", f"{label}.width"),
        height=_require_int(raw, "height", f"{label}.height"),
        encoding=_require_str(raw, "encoding", f"{label}.encoding"),
    )


def _specs_from_dicts(raw: Mapping[str, Any], label: str) -> dict[str, ValueSpec]:
    specs: dict[str, ValueSpec] = {}
    for key, item in raw.items():
        if not isinstance(key, str):
            raise ValueError(f"manifest field {label!r} has a non-string key")
        specs[key] = _require_value_spec(item, f"{label}.{key}")
    return specs


def _cameras_from_dicts(raw: Mapping[str, Any], label: str) -> dict[str, CameraSpec]:
    cameras: dict[str, CameraSpec] = {}
    for key, item in raw.items():
        if not isinstance(key, str):
            raise ValueError(f"manifest field {label!r} has a non-string key")
        cameras[key] = _require_camera(item, f"{label}.{key}")
    return cameras


def _build_from_dicts(raw: Mapping[str, Any], label: str) -> dict[str, str]:
    build: dict[str, str] = {}
    for key, item in raw.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise ValueError(f"manifest field {label!r} must be a JSON object of strings")
        build[key] = item
    return build
