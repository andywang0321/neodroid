"""Values and small pure helpers the hardware station composes.

``StationSettings`` is the config slice the hardware station receives; the DROID
gain and collision builders turn the frozen constants in :mod:`artoo.droid` into
the contract types; the rest validate arm state and camera frames and return
:class:`HardwareFault` values.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from . import droid
from .hardware.contract import (
    ArmState,
    CameraFrame,
    CollisionThresholds,
    HardwareFault,
    ImpedanceGains,
)

#: Keep targets this far inside the DROID joint limits (safety rules, docs/architecture.md).
JOINT_LIMIT_MARGIN_RAD = 0.01
GRIPPER_MIN = 0.0
GRIPPER_MAX = 1.0


@dataclass(frozen=True)
class StationSettings:
    """The hardware-station knobs that come from ``StationConfig``."""

    reset_on_start: bool = True
    reset_relative_dynamics: float = 0.1
    joint_margin_rad: float = JOINT_LIMIT_MARGIN_RAD
    camera_sizes: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    record_sizes: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    #: Optional position-mode reset pose; ``None`` means DROID's reset pose.
    reset_joints: tuple[float, ...] | None = None
    #: Pose held while the station is warm but idle; ``None`` means the reset pose.
    park_joints: tuple[float, ...] | None = None


def droid_gains() -> ImpedanceGains:
    """DROID's joint and Cartesian impedance gains, as ``franky`` wants them."""
    return ImpedanceGains(
        stiffness=tuple(float(value) for value in droid.KQ),
        damping=tuple(float(value) for value in droid.KQD),
        cartesian_stiffness=tuple(float(value) for value in np.diag(droid.KX)),
        cartesian_damping=tuple(float(value) for value in np.diag(droid.KXD)),
    )


def droid_collision_thresholds() -> CollisionThresholds:
    """DROID's 40 Nm / 40 N collision behaviour, on every joint and axis."""
    return CollisionThresholds(
        lower_torque=tuple(float(value) for value in droid.COLLISION_TORQUE),
        upper_torque=tuple(float(value) for value in droid.COLLISION_TORQUE),
        lower_force=tuple(float(value) for value in droid.COLLISION_FORCE),
        upper_force=tuple(float(value) for value in droid.COLLISION_FORCE),
    )


def state_fault(state: ArmState) -> HardwareFault | None:
    """A non-zero robot error is a reflex (session ends); malformed state is a bug."""
    if state.error_code != 0:
        return HardwareFault("reflex", state.error_message or f"arm error code {state.error_code}")
    problems = state.problems()
    return HardwareFault("command", "; ".join(problems)) if problems else None


def frame_problem(key: str, frame: CameraFrame, expected: tuple[int, int] | None) -> str | None:
    """Why ``frame`` is not an RGB8 ``(H, W, 3)`` image of the expected size, or ``None``."""
    rgb = np.asarray(frame.rgb)
    if rgb.dtype != np.uint8:
        return f"camera {key!r} frame dtype is {rgb.dtype}, expected uint8"
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return f"camera {key!r} frame shape is {rgb.shape}, expected (height, width, 3)"
    if expected is not None and rgb.shape[:2] != (expected[1], expected[0]):
        return f"camera {key!r} frame shape is {rgb.shape[:2]}, config says {expected} (width, height)"
    return None


def clip(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into ``[low, high]``."""
    return min(max(value, low), high)
