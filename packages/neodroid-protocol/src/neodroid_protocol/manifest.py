"""Manifest (de)serialisation and validation (contract §5, §10, §11)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .types import CAMERA_ENCODINGS, DTYPES, CameraSpec, Manifest, ValueSpec


def manifest_to_dict(manifest: Manifest) -> dict[str, Any]:
    """Serialise a manifest to the JSON object shape of contract §5."""
    return {
        "station": manifest.station,
        "api_version": manifest.api_version,
        "rate_hz": manifest.rate_hz,
        "capabilities": list(manifest.capabilities),
        "action": {
            "shape": list(manifest.action.shape),
            "dtype": manifest.action.dtype,
            "names": list(manifest.action_names),
        },
        "observations": _specs_to_dicts(manifest.observations),
        "diagnostics": _specs_to_dicts(manifest.diagnostics),
        "cameras": _cameras_to_dicts(manifest.cameras),
        "build": dict(manifest.build),
    }


def manifest_from_dict(data: Mapping[str, Any]) -> Manifest:
    """Parse the JSON object shape of contract §5; raise ``ValueError`` when malformed."""
    if not isinstance(data, Mapping):
        raise ValueError("manifest must be a JSON object")
    action = _require_mapping(data, "action")
    return Manifest(
        station=_require_str(data, "station"),
        api_version=_require_str(data, "api_version"),
        rate_hz=_require_number(data, "rate_hz"),
        capabilities=_require_str_tuple(data, "capabilities"),
        action=_require_value_spec(action, "action"),
        action_names=_require_str_tuple(action, "names", "action.names"),
        observations=_specs_from_dicts(_require_mapping(data, "observations"), "observations"),
        diagnostics=_specs_from_dicts(_require_mapping(data, "diagnostics"), "diagnostics"),
        cameras=_cameras_from_dicts(_require_mapping(data, "cameras"), "cameras"),
        build=_build_from_dicts(_require_mapping(data, "build"), "build"),
    )


def validate_manifest(manifest: Manifest) -> list[str]:
    """Return human-readable problems with ``manifest``; an empty list means valid."""
    problems = _identity_problems(manifest)
    problems += _value_spec_problems(manifest.action, "action")
    problems += _named_spec_problems(manifest.observations, "observations")
    problems += _named_spec_problems(manifest.diagnostics, "diagnostics")
    problems += _camera_problems(manifest.cameras)
    problems += _action_name_problems(manifest.action_names)
    return problems


def _identity_problems(manifest: Manifest) -> list[str]:
    problems: list[str] = []
    if not manifest.station:
        problems.append("station must be non-empty")
    if not manifest.api_version:
        problems.append("api_version must be non-empty")
    if not math.isfinite(manifest.rate_hz) or manifest.rate_hz <= 0:
        problems.append("rate_hz must be finite and positive")
    return problems


def _value_spec_problems(spec: ValueSpec, label: str) -> list[str]:
    problems: list[str] = []
    if spec.dtype not in DTYPES:
        problems.append(f"unknown dtype {spec.dtype!r} for {label}")
    for dimension in spec.shape:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            problems.append(f"{label} shape must contain positive integers, got {dimension!r}")
    return problems


def _named_spec_problems(specs: Mapping[str, ValueSpec], group: str) -> list[str]:
    problems: list[str] = []
    for key, spec in specs.items():
        problems += _value_spec_problems(spec, f"{group}.{key}")
    return problems


def _camera_problems(cameras: Mapping[str, CameraSpec]) -> list[str]:
    problems: list[str] = []
    for key, camera in cameras.items():
        if camera.encoding not in CAMERA_ENCODINGS:
            problems.append(f"unsupported camera encoding {camera.encoding!r} for {key}")
    return problems


def _action_name_problems(names: tuple[str, ...]) -> list[str]:
    if not names:
        return ["action names must be non-empty"]
    return [f"action name at index {index} must be non-empty" for index, name in enumerate(names) if not name]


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


def _specs_to_dicts(specs: Mapping[str, ValueSpec]) -> dict[str, Any]:
    return {key: {"shape": list(spec.shape), "dtype": spec.dtype} for key, spec in specs.items()}


def _cameras_to_dicts(cameras: Mapping[str, CameraSpec]) -> dict[str, Any]:
    return {
        key: {"width": camera.width, "height": camera.height, "encoding": camera.encoding}
        for key, camera in cameras.items()
    }
