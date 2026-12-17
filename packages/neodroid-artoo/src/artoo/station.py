"""The real station behind the shared session: arm, cameras and gripper.

The station maps one DROID action to an absolute joint target with the frozen
``droid`` constants, guards the joint limits, sends the target to the arm's
impedance motion, and returns the M0 observation values plus one RGB8 frame per
configured camera. Hardware failures are :class:`HardwareFault` values; the
session maps them to the retryable ``hardware_fault`` wire error (M4 contract).
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import droid
from .hardware.contract import (
    ArmPort,
    ArmState,
    CameraFrame,
    CameraPort,
    CollisionThresholds,
    GripperPort,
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


class HardwareStation:
    """``ArmPort`` + cameras + gripper composed into one session ``StationPort``."""

    def __init__(
        self,
        arm: ArmPort,
        cameras: Mapping[str, CameraPort],
        gripper: GripperPort,
        settings: StationSettings,
    ) -> None:
        self._arm = arm
        self._cameras = dict(cameras)
        self._gripper = gripper
        self._settings = settings
        self._q_d: np.ndarray | None = None
        self._normalizations = 0
        self._lock = threading.RLock()

    def reset(self) -> HardwareFault | None:
        """Stop any running motion, recover, configure, move to the reset pose, start impedance."""
        with self._lock:
            target = (self._settings.reset_joints or droid.RESET_JOINTS) if self._settings.reset_on_start else None
            return self._prepare(target)

    def hold(self) -> HardwareFault | None:
        """Start impedance at the measured pose without moving the arm."""
        with self._lock:
            return self._prepare(None)

    def park(self) -> HardwareFault | None:
        """Move to the park pose (reset pose by default), open the gripper, and hold."""
        with self._lock:
            target = self._settings.park_joints or self._settings.reset_joints
            return self._prepare(target if target is not None else droid.RESET_JOINTS)

    def pause_cameras(self) -> None:
        """Stop grabbing new frames while keeping the camera SDKs open."""
        with self._lock:
            for camera in self._cameras.values():
                camera.pause()

    def resume_cameras(self) -> None:
        """Restart grabbing before a client session."""
        with self._lock:
            for camera in self._cameras.values():
                camera.resume()

    def _prepare(self, target: np.ndarray | tuple[float, ...] | None) -> HardwareFault | None:
        """Apply the common reset sequence; ``target=None`` holds the measured pose."""
        fault = self._arm.stop_impedance()
        if fault is None:
            fault = self._arm.recover()
        if fault is None:
            fault = self._arm.set_collision_behavior(droid_collision_thresholds())
        if fault is None and target is not None:
            fault = self._arm.move_to(np.asarray(target, dtype=np.float64), self._settings.reset_relative_dynamics)
        if fault is None:
            fault = self._arm.start_impedance(droid_gains())
        if fault is None:
            fault = self._gripper.command(0.0)
        if fault is None:
            fault = self._seed_target(target)
        if fault is None:
            self._normalizations = 0
        return fault

    def _seed_target(self, target: np.ndarray | tuple[float, ...] | None) -> HardwareFault | None:
        """Seed the observed target: the motion target, or the measured q for a hold."""
        if target is not None:
            self._q_d = np.asarray(target, dtype=np.float64).copy()
            return None
        state = self._arm.read()
        if isinstance(state, HardwareFault):
            return state
        fault = _state_fault(state)
        if fault is not None:
            return fault
        self._q_d = np.asarray(state.q, dtype=np.float64).copy()
        return None

    def apply(self, action: object, mode: str = "joint_velocity") -> HardwareFault | str | None:
        """Map one action through the selected action mode and send the target."""
        if mode != "joint_velocity":
            return f"unsupported action mode {mode!r}"
        values, problem = droid.parse_action(action)
        if problem is not None:
            return problem
        state = self._arm.read()
        if isinstance(state, HardwareFault):
            return state
        fault = _state_fault(state)
        if fault is not None:
            return fault
        q_d = self._target(state.q, values)
        if not droid.within_limits(q_d, self._settings.joint_margin_rad):
            return "action target is outside the DROID joint limits"
        fault = self._arm.set_target(q_d)
        if fault is not None:
            return fault
        self._q_d = q_d
        if values is not None:
            fault = self._gripper.command(_clip(values[droid.DOF], GRIPPER_MIN, GRIPPER_MAX))
            if fault is not None:
                return fault
        return None

    def observe(self) -> Mapping[str, list[float]] | HardwareFault:
        """The M0 observation values from one fresh arm and gripper read."""
        state = self._arm.read()
        if isinstance(state, HardwareFault):
            return state
        fault = _state_fault(state)
        if fault is not None:
            return fault
        grip = self._gripper.read()
        if isinstance(grip, HardwareFault):
            return grip
        if not np.isfinite(grip):
            return HardwareFault("command", "gripper position is not finite")
        target = state.q if self._q_d is None else self._q_d
        return {
            "observation/joint_position": [float(value) for value in state.q],
            "observation/joint_velocity": [float(value) for value in state.dq],
            "observation/gripper_position": [float(grip)],
            "observation/joint_target": [float(value) for value in target],
        }

    def images(self) -> Mapping[str, np.ndarray] | HardwareFault:
        """One fresh RGB8 frame per configured camera key."""
        images: dict[str, np.ndarray] = {}
        for key, camera in self._cameras.items():
            frame = camera.read()
            if isinstance(frame, HardwareFault):
                return frame
            problem = _frame_problem(key, frame, self._settings.camera_sizes.get(key))
            if problem is not None:
                return HardwareFault("camera", problem)
            images[key] = np.asarray(frame.rgb)
        return images

    def spec(self) -> Mapping[str, Any]:
        """Station-owned spec counters merged into the session's spec response."""
        return {"action_normalizations": self._normalizations}

    def close(self) -> None:
        """Stop the impedance motion, then close cameras, gripper and arm."""
        with self._lock:
            self._arm.stop_impedance()
            for camera in self._cameras.values():
                camera.close()
            self._gripper.close()
            self._arm.close()

    def _target(self, q_measured: np.ndarray, values: tuple[float, ...] | None) -> np.ndarray:
        if values is None:
            return self._q_d if self._q_d is not None else np.asarray(q_measured, dtype=np.float64)
        if max(abs(value) for value in values[: droid.DOF]) > 1.0:
            self._normalizations += 1
        return droid.target_from_action(q_measured, values)


def _state_fault(state: ArmState) -> HardwareFault | None:
    """A non-zero robot error is a reflex (session ends); malformed state is a bug."""
    if state.error_code != 0:
        return HardwareFault("reflex", state.error_message or f"arm error code {state.error_code}")
    problems = state.problems()
    return HardwareFault("command", "; ".join(problems)) if problems else None


def _frame_problem(key: str, frame: CameraFrame, expected: tuple[int, int] | None) -> str | None:
    rgb = np.asarray(frame.rgb)
    if rgb.dtype != np.uint8:
        return f"camera {key!r} frame dtype is {rgb.dtype}, expected uint8"
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return f"camera {key!r} frame shape is {rgb.shape}, expected (height, width, 3)"
    if expected is not None and rgb.shape[:2] != (expected[1], expected[0]):
        return f"camera {key!r} frame shape is {rgb.shape[:2]}, config says {expected} (width, height)"
    return None


def _clip(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)
