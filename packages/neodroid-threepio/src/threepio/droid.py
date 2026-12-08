"""The π0.5-DROID observation and action adapters (design §4b)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np

from .exceptions import ProtocolError

ACTION_SIZE = 8
JOINT_COUNT = 7
JOINT_VELOCITY_KEY = "arm.joint_velocity"
GRIPPER_KEY = "gripper.position"
OPENPI_OBSERVATION_KEYS = (
    "observation/exterior_image_1_left",
    "observation/wrist_image_left",
    "observation/joint_position",
    "observation/gripper_position",
)


def to_openpi(obs: Mapping[str, Any], prompt: str) -> dict[str, Any]:
    """Build the π0.5-DROID policy request from a station observation dict."""
    if not isinstance(prompt, str):
        raise ProtocolError("prompt must be a string")
    request: dict[str, Any] = {}
    for key in OPENPI_OBSERVATION_KEYS:
        if key not in obs:
            raise ProtocolError(f"observation is missing the policy key {key!r}")
        request[key] = obs[key]
    request["prompt"] = prompt
    return request


def action_from(vector_or_dict: object) -> np.ndarray:
    """Canonicalise a step action to a finite ``np.ndarray`` of shape ``(8,)``."""
    if isinstance(vector_or_dict, Mapping):
        values = _from_named_dict(cast(Mapping[str, Any], vector_or_dict))
    else:
        values = _sequence_values(vector_or_dict, ACTION_SIZE, "action")
    return np.asarray(values, dtype=np.float64)


def to_action_dict(action: object) -> dict[str, Any]:
    """Express a canonical action in the named dict form accepted by ``step``."""
    vector = action_from(action)
    return {
        JOINT_VELOCITY_KEY: tuple(float(value) for value in vector[:JOINT_COUNT]),
        GRIPPER_KEY: float(vector[JOINT_COUNT]),
    }


def _from_named_dict(raw: Mapping[str, Any]) -> list[float]:
    unknown = sorted(set(raw) - {JOINT_VELOCITY_KEY, GRIPPER_KEY})
    if unknown:
        raise ProtocolError(f"unknown action keys {unknown}")
    missing = [key for key in (JOINT_VELOCITY_KEY, GRIPPER_KEY) if key not in raw]
    if missing:
        raise ProtocolError(f"missing action keys {missing}")
    joints = _sequence_values(raw[JOINT_VELOCITY_KEY], JOINT_COUNT, JOINT_VELOCITY_KEY)
    return joints + [_finite_number(raw[GRIPPER_KEY], GRIPPER_KEY)]


def _sequence_values(raw: object, size: int, label: str) -> list[float]:
    if isinstance(raw, np.ndarray):
        if raw.shape != (size,):
            raise ProtocolError(f"{label} must have shape ({size},), got {raw.shape}")
        values = [float(value) for value in np.asarray(raw).reshape(-1)]
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        values = list(raw)
        if len(values) != size:
            raise ProtocolError(f"{label} must have {size} values, got {len(values)}")
    else:
        raise ProtocolError(f"{label} must be a sequence of {size} floats")
    return [_finite_number(value, f"{label}[{index}]") for index, value in enumerate(values)]


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ProtocolError(f"{label} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ProtocolError(f"{label} must be finite")
    return number
