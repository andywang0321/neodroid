"""Shared fixtures for the protocol tests (not a test module).

The manifest below is transcribed from ``docs/contract.md`` §5 so the tests
state the contract instead of deriving it from the implementation.
"""

from __future__ import annotations

from typing import Any

from neodroid_protocol.types import (
    ActionModeSpec,
    CameraSpec,
    Manifest,
    RecordingSpec,
    ValueSpec,
)


def joint_names() -> tuple[str, ...]:
    return tuple(f"joint_velocity_{index}" for index in range(1, 8)) + ("gripper_position",)


def cartesian_names() -> tuple[str, ...]:
    return (
        "linear_velocity_x",
        "linear_velocity_y",
        "linear_velocity_z",
        "angular_velocity_x",
        "angular_velocity_y",
        "angular_velocity_z",
        "gripper_position",
    )


def sample_action_modes() -> dict[str, ActionModeSpec]:
    return {
        "joint_velocity": ActionModeSpec(
            shape=(8,),
            dtype="float32",
            names=joint_names(),
            frame="joint",
            normalization="max_abs",
            scales=(0.2,) * 7,
        ),
        "cartesian_velocity": ActionModeSpec(
            shape=(7,),
            dtype="float32",
            names=cartesian_names(),
            frame="base",
            normalization="l2",
            scales=(0.075, 0.075, 0.075, 0.15, 0.15, 0.15),
        ),
    }


def _observations() -> dict[str, ValueSpec]:
    return {
        "observation/joint_position": ValueSpec(shape=(7,), dtype="float32"),
        "observation/joint_velocity": ValueSpec(shape=(7,), dtype="float32"),
        "observation/gripper_position": ValueSpec(shape=(1,), dtype="float32"),
    }


def _diagnostics() -> dict[str, ValueSpec]:
    return {
        "neodroid/tick": ValueSpec(shape=(), dtype="int64"),
        "neodroid/t_capture_ns": ValueSpec(shape=(), dtype="int64"),
        "neodroid/dt_ns": ValueSpec(shape=(), dtype="int64"),
        "neodroid/request_seq": ValueSpec(shape=(), dtype="int64"),
        "neodroid/prev_action_seq": ValueSpec(shape=(), dtype="int64"),
        "neodroid/prev_action_t_apply_ns": ValueSpec(shape=(), dtype="int64"),
    }


def _cameras() -> dict[str, CameraSpec]:
    return {
        "observation/wrist_image_left": CameraSpec(width=320, height=180, encoding="rgb8"),
        "observation/exterior_image_1_left": CameraSpec(width=320, height=180, encoding="rgb8"),
    }


def _build() -> dict[str, str]:
    return {"artoo": "0.1.0", "protocol": "2.0", "station_config": "mock-v0"}


def sample_manifest() -> Manifest:
    """The contract §5 manifest as the frozen dataclasses."""
    return Manifest(
        station="mock",
        api_version="2.0",
        rate_hz=15.0,
        capabilities=("reset", "step", "spec", "record", "datasets"),
        action_modes=sample_action_modes(),
        observations=_observations(),
        diagnostics=_diagnostics(),
        cameras=_cameras(),
        recording=RecordingSpec(formats=("v2.1", "v3.0"), datasets_port=9091),
        build=_build(),
    )


def _observation_dicts() -> dict[str, dict[str, Any]]:
    return {
        "observation/joint_position": {"shape": [7], "dtype": "float32"},
        "observation/joint_velocity": {"shape": [7], "dtype": "float32"},
        "observation/gripper_position": {"shape": [1], "dtype": "float32"},
    }


def _diagnostic_dicts() -> dict[str, dict[str, Any]]:
    return {
        "neodroid/tick": {"shape": [], "dtype": "int64"},
        "neodroid/t_capture_ns": {"shape": [], "dtype": "int64"},
        "neodroid/dt_ns": {"shape": [], "dtype": "int64"},
        "neodroid/request_seq": {"shape": [], "dtype": "int64"},
        "neodroid/prev_action_seq": {"shape": [], "dtype": "int64"},
        "neodroid/prev_action_t_apply_ns": {"shape": [], "dtype": "int64"},
    }


def _camera_dicts() -> dict[str, dict[str, Any]]:
    return {
        "observation/wrist_image_left": {"width": 320, "height": 180, "encoding": "rgb8"},
        "observation/exterior_image_1_left": {"width": 320, "height": 180, "encoding": "rgb8"},
    }


def _mode_dicts() -> dict[str, dict[str, Any]]:
    return {
        "joint_velocity": {
            "shape": [8],
            "dtype": "float32",
            "names": list(joint_names()),
            "frame": "joint",
            "normalization": "max_abs",
            "scales": [0.2] * 7,
        },
        "cartesian_velocity": {
            "shape": [7],
            "dtype": "float32",
            "names": list(cartesian_names()),
            "frame": "base",
            "normalization": "l2",
            "scales": [0.075, 0.075, 0.075, 0.15, 0.15, 0.15],
        },
    }


def sample_manifest_dict() -> dict[str, Any]:
    """The contract §5 manifest as the JSON object that travels on the wire."""
    return {
        "station": "mock",
        "api_version": "2.0",
        "rate_hz": 15.0,
        "capabilities": ["reset", "step", "spec", "record", "datasets"],
        "action_modes": _mode_dicts(),
        "observations": _observation_dicts(),
        "diagnostics": _diagnostic_dicts(),
        "cameras": _camera_dicts(),
        "recording": {"formats": ["v2.1", "v3.0"], "datasets_port": 9091},
        "build": _build(),
    }
