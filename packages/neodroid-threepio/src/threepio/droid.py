"""The π0.5-DROID observation and action adapters (design §4b).

Actions are joint-velocity 8-vectors by default and cartesian-velocity
7-vectors in the cartesian mode; a named dict selects its mode from the arm key.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np

from .exceptions import ProtocolError

ACTION_SIZE = 8
JOINT_COUNT = 7
CARTESIAN_SIZE = 7
CARTESIAN_DOF = 6
JOINT_VELOCITY_MODE = "joint_velocity"
CARTESIAN_VELOCITY_MODE = "cartesian_velocity"
DEFAULT_ACTION_MODE = JOINT_VELOCITY_MODE
JOINT_VELOCITY_KEY = "arm.joint_velocity"
CARTESIAN_VELOCITY_KEY = "arm.cartesian_velocity"
GRIPPER_KEY = "gripper.position"
OPENPI_OBSERVATION_KEYS = (
    "observation/exterior_image_1_left",
    "observation/wrist_image_left",
    "observation/joint_position",
    "observation/gripper_position",
)
_MODE_LAYOUTS = {
    JOINT_VELOCITY_MODE: (JOINT_VELOCITY_KEY, JOINT_COUNT),
    CARTESIAN_VELOCITY_MODE: (CARTESIAN_VELOCITY_KEY, CARTESIAN_DOF),
}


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


def resolve_action_mode(action: object, action_mode: str = DEFAULT_ACTION_MODE) -> str:
    """Return the mode a step action names.

    A mapping picks the mode from its arm key; ``action_mode`` must then be the
    default or agree with it. Any other action uses ``action_mode``.
    """
    if not isinstance(action_mode, str) or not action_mode:
        raise ProtocolError("action_mode must be a non-empty string")
    if isinstance(action, Mapping):
        inferred = _mode_from_dict(cast(Mapping[str, Any], action))
        if action_mode != DEFAULT_ACTION_MODE and action_mode != inferred:
            raise ProtocolError(f"action_mode {action_mode!r} conflicts with the dict's mode {inferred!r}")
        return inferred
    return action_mode


def action_from(vector_or_dict: object, action_mode: str = DEFAULT_ACTION_MODE) -> np.ndarray:
    """Canonicalise an action for its mode to a finite ``float64`` vector.

    A mapping picks the mode from ``arm.joint_velocity`` or
    ``arm.cartesian_velocity``; other inputs use ``action_mode``.
    """
    mode = resolve_action_mode(vector_or_dict, action_mode)
    if isinstance(vector_or_dict, Mapping):
        raw = _from_named_dict(cast(Mapping[str, Any], vector_or_dict), mode)
        return np.asarray(raw, dtype=np.float64)
    return action_vector(vector_or_dict, _mode_size(mode))


def action_vector(raw: object, size: int, label: str = "action") -> np.ndarray:
    """Canonicalise a raw sequence to a finite ``float64`` vector of ``size`` values."""
    return np.asarray(_sequence_values(raw, size, label), dtype=np.float64)


def to_action_dict(action: object, action_mode: str = DEFAULT_ACTION_MODE) -> dict[str, Any]:
    """Express an action in the named dict form accepted by ``Robot.step``."""
    mode = resolve_action_mode(action, action_mode)
    vector = action_from(action, mode)
    arm_key, arm_size = _mode_layout(mode)
    return {
        arm_key: tuple(float(value) for value in vector[:arm_size]),
        GRIPPER_KEY: float(vector[arm_size]),
    }


def _mode_from_dict(raw: Mapping[str, Any]) -> str:
    present = [mode for mode, (key, _size) in _MODE_LAYOUTS.items() if key in raw]
    if not present:
        expected = sorted(key for key, _size in _MODE_LAYOUTS.values())
        raise ProtocolError(f"action dict is missing an arm key; expected one of {expected}")
    if len(present) > 1:
        names = sorted(_MODE_LAYOUTS[mode][0] for mode in present)
        raise ProtocolError(f"action dict names more than one arm mode: {names}")
    return present[0]


def _from_named_dict(raw: Mapping[str, Any], mode: str) -> list[float]:
    arm_key, arm_size = _mode_layout(mode)
    unknown = sorted(set(raw) - {arm_key, GRIPPER_KEY})
    if unknown:
        raise ProtocolError(f"unknown action keys {unknown}")
    missing = [key for key in (arm_key, GRIPPER_KEY) if key not in raw]
    if missing:
        raise ProtocolError(f"missing action keys {missing}")
    arm = _sequence_values(raw[arm_key], arm_size, arm_key)
    return arm + [_finite_number(raw[GRIPPER_KEY], GRIPPER_KEY)]


def _mode_layout(mode: str) -> tuple[str, int]:
    layout = _MODE_LAYOUTS.get(mode)
    if layout is None:
        raise ProtocolError(f"unknown action mode {mode!r}; expected one of {sorted(_MODE_LAYOUTS)}")
    return layout


def _mode_size(mode: str) -> int:
    _arm_key, arm_size = _mode_layout(mode)
    return arm_size + 1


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
