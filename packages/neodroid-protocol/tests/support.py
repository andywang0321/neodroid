"""Shared fixtures for the protocol tests (not a test module).

The manifest below is transcribed from ``docs/contract.md`` §5 so the tests
state the contract instead of deriving it from the implementation.
"""

from __future__ import annotations

from typing import Any

from neodroid_protocol.types import CameraSpec, Manifest, ValueSpec


def _action_names() -> tuple[str, ...]:
    return (
        "joint_velocity_1",
        "joint_velocity_2",
        "joint_velocity_3",
        "joint_velocity_4",
        "joint_velocity_5",
        "joint_velocity_6",
        "joint_velocity_7",
        "gripper_position",
    )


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
    return {"artoo": "0.1.0", "protocol": "1.0", "station_config": "mock-v0"}


def sample_manifest() -> Manifest:
    """The contract §5 manifest as the frozen dataclasses."""
    return Manifest(
        station="mock",
        api_version="1.0",
        rate_hz=15.0,
        capabilities=("reset", "step", "spec"),
        action=ValueSpec(shape=(8,), dtype="float32"),
        action_names=_action_names(),
        observations=_observations(),
        diagnostics=_diagnostics(),
        cameras=_cameras(),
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


def sample_manifest_dict() -> dict[str, Any]:
    """The contract §5 manifest as the JSON object that travels on the wire."""
    return {
        "station": "mock",
        "api_version": "1.0",
        "rate_hz": 15.0,
        "capabilities": ["reset", "step", "spec"],
        "action": {
            "shape": [8],
            "dtype": "float32",
            "names": list(_action_names()),
        },
        "observations": _observation_dicts(),
        "diagnostics": _diagnostic_dicts(),
        "cameras": _camera_dicts(),
        "build": _build(),
    }
