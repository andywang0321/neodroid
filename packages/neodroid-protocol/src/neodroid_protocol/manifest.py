"""Manifest (de)serialisation and validation (contract §5, §10, §11)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from ._fields import (
    _build_from_dicts,
    _cameras_from_dicts,
    _modes_from_dicts,
    _recording_from_dict,
    _require_mapping,
    _require_number,
    _require_str,
    _require_str_tuple,
    _specs_from_dicts,
)
from .types import (
    ACTION_FRAMES,
    ACTION_NORMALIZATIONS,
    CAMERA_ENCODINGS,
    DTYPES,
    RECORDING_FORMATS,
    ActionModeSpec,
    CameraSpec,
    Manifest,
    RecordingSpec,
    ValueSpec,
)


def manifest_to_dict(manifest: Manifest) -> dict[str, Any]:
    """Serialise a manifest to the JSON object shape of contract §5."""
    return {
        "station": manifest.station,
        "api_version": manifest.api_version,
        "rate_hz": manifest.rate_hz,
        "capabilities": list(manifest.capabilities),
        "action_modes": {name: _mode_to_dict(mode) for name, mode in manifest.action_modes.items()},
        "observations": _specs_to_dicts(manifest.observations),
        "diagnostics": _specs_to_dicts(manifest.diagnostics),
        "cameras": _cameras_to_dicts(manifest.cameras),
        "recording": _recording_to_dict(manifest.recording),
        "build": dict(manifest.build),
    }


def manifest_from_dict(data: Mapping[str, Any]) -> Manifest:
    """Parse the JSON object shape of contract §5; raise ``ValueError`` when malformed."""
    if not isinstance(data, Mapping):
        raise ValueError("manifest must be a JSON object")
    return Manifest(
        station=_require_str(data, "station"),
        api_version=_require_str(data, "api_version"),
        rate_hz=_require_number(data, "rate_hz"),
        capabilities=_require_str_tuple(data, "capabilities"),
        action_modes=_modes_from_dicts(_require_mapping(data, "action_modes"), "action_modes"),
        observations=_specs_from_dicts(_require_mapping(data, "observations"), "observations"),
        diagnostics=_specs_from_dicts(_require_mapping(data, "diagnostics"), "diagnostics"),
        cameras=_cameras_from_dicts(_require_mapping(data, "cameras"), "cameras"),
        recording=_recording_from_dict(_require_mapping(data, "recording")),
        build=_build_from_dicts(_require_mapping(data, "build"), "build"),
    )


def validate_manifest(manifest: Manifest) -> list[str]:
    """Return human-readable problems with ``manifest``; an empty list means valid."""
    problems = _identity_problems(manifest)
    problems += _modes_problems(manifest.action_modes)
    problems += _named_spec_problems(manifest.observations, "observations")
    problems += _named_spec_problems(manifest.diagnostics, "diagnostics")
    problems += _camera_problems(manifest.cameras)
    problems += _recording_problems(manifest.recording)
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


def _value_spec_problems(spec: ValueSpec | ActionModeSpec, label: str) -> list[str]:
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


def _mode_problems(mode: ActionModeSpec, label: str) -> list[str]:
    problems = _value_spec_problems(mode, label)
    if len(mode.shape) != 1:
        problems.append(f"{label}.shape must be a one-dimensional size")
    if not mode.names:
        problems.append(f"{label}.names must be non-empty")
    if len(mode.shape) == 1 and len(mode.names) != mode.shape[0]:
        problems.append(f"{label}.names must have one name per component, got {len(mode.names)}")
    if any(not name for name in mode.names):
        problems.append(f"{label}.names must not contain empty names")
    if len(set(mode.names)) != len(mode.names):
        problems.append(f"{label}.names must be unique")
    if mode.frame not in ACTION_FRAMES:
        problems.append(f"{label}.frame must be one of {list(ACTION_FRAMES)}, got {mode.frame!r}")
    if mode.normalization not in ACTION_NORMALIZATIONS:
        problems.append(f"{label}.normalization must be one of {list(ACTION_NORMALIZATIONS)}")
    if len(mode.scales) != max(len(mode.names) - 1, 0):
        problems.append(f"{label}.scales must have one value per non-gripper component")
    for index, scale in enumerate(mode.scales):
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            problems.append(f"{label}.scales[{index}] must be finite and positive")
    return problems


def _modes_problems(modes: Mapping[str, ActionModeSpec]) -> list[str]:
    if not modes:
        return ["action_modes must declare at least one action mode"]
    problems: list[str] = []
    for name, mode in modes.items():
        if not isinstance(name, str) or not name:
            problems.append(f"action mode names must be non-empty strings, got {name!r}")
            continue
        problems += _mode_problems(mode, f"action_modes.{name}")
    return problems


def _recording_problems(recording: RecordingSpec) -> list[str]:
    problems: list[str] = []
    for fmt in recording.formats:
        if fmt not in RECORDING_FORMATS:
            problems.append(f"unknown recording format {fmt!r}")
    if isinstance(recording.datasets_port, bool) or not isinstance(recording.datasets_port, int):
        problems.append("recording.datasets_port must be an integer")
    elif not 0 <= recording.datasets_port <= 65535:
        problems.append("recording.datasets_port must be in 0..65535")
    return problems


def _camera_problems(cameras: Mapping[str, CameraSpec]) -> list[str]:
    problems: list[str] = []
    for key, camera in cameras.items():
        if camera.encoding not in CAMERA_ENCODINGS:
            problems.append(f"unsupported camera encoding {camera.encoding!r} for {key}")
    return problems


def _specs_to_dicts(specs: Mapping[str, ValueSpec]) -> dict[str, Any]:
    return {key: {"shape": list(spec.shape), "dtype": spec.dtype} for key, spec in specs.items()}


def _mode_to_dict(mode: ActionModeSpec) -> dict[str, Any]:
    return {
        "shape": list(mode.shape),
        "dtype": mode.dtype,
        "names": list(mode.names),
        "frame": mode.frame,
        "normalization": mode.normalization,
        "scales": list(mode.scales),
    }


def _recording_to_dict(recording: RecordingSpec) -> dict[str, Any]:
    return {"formats": list(recording.formats), "datasets_port": recording.datasets_port}


def _cameras_to_dicts(cameras: Mapping[str, CameraSpec]) -> dict[str, Any]:
    return {
        key: {"width": camera.width, "height": camera.height, "encoding": camera.encoding}
        for key, camera in cameras.items()
    }
