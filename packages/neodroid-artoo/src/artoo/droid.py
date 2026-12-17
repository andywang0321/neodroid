"""DROID's constants and action convention, as used by the real station.

Sources (same as the archived reference toolkit in ``archive/validation/polymetis_reference``):

- ``droid-dataset/droid/config/panda/franka_hardware.yaml`` (gains, limits)
- ``droid/robot_env.py`` (reset pose)
- ``droid/robot_ik/robot_ik_solver.py`` and ``droid/franka/robot.py``
  (the 0.2 rad action scale and max-|v| normalization)

The law itself lives in `franky`; this module only says which numbers to give
it and how to turn a policy action into an absolute joint target.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

DOF = 7
ACTION_SIZE = 8  # 7 normalized joint velocities + 1 gripper position
CARTESIAN_ACTION_SIZE = 7  # 6 normalized Cartesian velocities + 1 gripper position
CARTESIAN_DOF = 6
CONTROL_HZ = 15.0
CONTROL_PERIOD_S = 1.0 / CONTROL_HZ

#: DROID scales a normalized velocity by this to get a per-tick joint delta (rad).
ACTION_SCALE = 0.2

#: DROID's teleop Cartesian scale: a unit-normalized 6-vector becomes this
#: per-tick end-effector delta (linear in m, angular in rad).
MAX_LIN_DELTA = 0.075
MAX_ROT_DELTA = 0.15
#: DROID's teleop nullspace / regularization / joint-limit margin constants.
NULLSPACE_GAIN = 0.025
REGULARIZATION_WEIGHT = 1e-2
JOINT_LIMIT_MARGIN_RAD = 0.3

KQ = np.array([40.0, 30.0, 50.0, 25.0, 35.0, 25.0, 10.0])
KQD = np.array([4.0, 6.0, 5.0, 5.0, 3.0, 2.0, 1.0])
KX = np.diag([400.0, 400.0, 400.0, 15.0, 15.0, 15.0])
KXD = np.diag([37.0, 37.0, 37.0, 2.0, 2.0, 2.0])

TORQUE_LIMITS = np.array([86.0] * 4 + [11.5] * 3)
JOINT_LIMITS = np.array(
    [
        [-2.8973, 2.8973],
        [-1.7628, 1.7628],
        [-2.8973, 2.8973],
        [-3.0718, -0.0698],
        [-2.8973, 2.8973],
        [-0.0175, 3.7525],
        [-2.8973, 2.8973],
    ]
)
JOINT_VEL_LIMITS = np.array([2.075] * 4 + [2.51] * 3)

#: DROID's reset pose: (0, -pi/5, 0, -4pi/5, 0, 3pi/5, 0).
RESET_JOINTS = np.array([0.0, -math.pi / 5.0, 0.0, -4.0 * math.pi / 5.0, 0.0, 3.0 * math.pi / 5.0, 0.0])

#: DROID's collision behaviour: 40 Nm / 40 N on every joint and axis.
COLLISION_TORQUE = (40.0,) * DOF
COLLISION_FORCE = (40.0,) * 6


def _parse_values(action: object, size: int) -> Tuple[Optional[Tuple[float, ...]], Optional[str]]:
    """Shared action parser: a list of exactly ``size`` finite numbers."""
    if action is None:
        return None, None
    if not isinstance(action, (list, tuple)):
        return None, "action must be a list of numbers"
    if len(action) != size:
        return None, f"action must have {size} values, got {len(action)}"
    values: list[float] = []
    for value in action:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, "action values must be numbers"
        if not math.isfinite(value):
            return None, "action values must be finite"
        values.append(float(value))
    return tuple(values), None


def parse_action(action: object) -> Tuple[Optional[Tuple[float, ...]], Optional[str]]:
    """Parse one step action; ``(None, None)`` is hold and ``(None, problem)`` is invalid."""
    return _parse_values(action, ACTION_SIZE)


def parse_cartesian_action(action: object) -> Tuple[Optional[Tuple[float, ...]], Optional[str]]:
    """Parse one ``cartesian_velocity`` step action; ``(None, None)`` is hold."""
    return _parse_values(action, CARTESIAN_ACTION_SIZE)


def normalize_velocity(v: np.ndarray) -> np.ndarray:
    """DROID's normalization: the largest absolute component never exceeds 1."""
    v = np.asarray(v, dtype=np.float64)
    return v / np.maximum(np.max(np.abs(v)), 1.0)


def normalize_cartesian_velocity(v: np.ndarray) -> np.ndarray:
    """DROID's l2 normalization: each triple is scaled only when its norm exceeds 1."""
    v = np.asarray(v, dtype=np.float64)
    linear = v[:3] / max(float(np.linalg.norm(v[:3])), 1.0)
    angular = v[3:6] / max(float(np.linalg.norm(v[3:6])), 1.0)
    return np.concatenate([linear, angular])


def cartesian_delta(values: Tuple[float, ...] | np.ndarray) -> np.ndarray:
    """Per-tick flange delta ``[linear * 0.075, angular * 0.15]`` for a 7-value action."""
    normalized = normalize_cartesian_velocity(np.asarray(values[:6], dtype=np.float64))
    return normalized * np.array([MAX_LIN_DELTA] * 3 + [MAX_ROT_DELTA] * 3)


def target_from_action(q_measured: np.ndarray, values: Tuple[float, ...]) -> np.ndarray:
    """Absolute joint target for one DROID action: ``q + 0.2 * normalize(v)``."""
    q = np.asarray(q_measured, dtype=np.float64)
    return q + ACTION_SCALE * normalize_velocity(np.asarray(values[:DOF], dtype=np.float64))


def reset_joints_problems(values: object) -> list[str]:
    """Validate an optional position-mode reset pose; an empty list means valid."""
    if values is None:
        return []
    if not isinstance(values, (tuple, list)) or len(values) != 7:
        return ["reset_joints must have 7 values"]
    finite = all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)
    if not finite:
        return ["reset_joints must contain finite numbers"]
    if any(float(v) < JOINT_LIMITS[i, 0] or float(v) > JOINT_LIMITS[i, 1] for i, v in enumerate(values)):
        return ["reset_joints must be inside the joint limits"]
    return []


def within_limits(q: np.ndarray, margin_rad: float) -> bool:
    """True when every joint is at least ``margin_rad`` inside its limit."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (DOF,):
        return False
    return bool(np.all(q >= JOINT_LIMITS[:, 0] + margin_rad) and np.all(q <= JOINT_LIMITS[:, 1] - margin_rad))
