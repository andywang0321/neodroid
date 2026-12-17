"""The real station behind the shared session: arm, cameras and gripper.

The station maps one action through the selected mode to an absolute joint
target with the frozen ``droid`` constants, guards the joint limits, sends the
target to the arm's impedance motion, and returns the M0 observation values plus
one RGB8 frame per configured camera. ``joint_velocity`` is the DROID action;
``cartesian_velocity`` is a base-frame flange twist resolved by the pure-numpy
IK in :mod:`artoo.teleop`. ``record_images`` adds the record-resolution frames
the recorder writes. Hardware failures are :class:`HardwareFault` values; the
session maps them to the retryable ``hardware_fault`` wire error.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from typing import Any

import numpy as np

from . import droid, teleop
from .hardware.contract import ArmPort, CameraPort, GripperPort, HardwareFault
from .station_support import (
    GRIPPER_MAX,
    GRIPPER_MIN,
    StationSettings,
    clip,
    droid_collision_thresholds,
    droid_gains,
    frame_problem,
    state_fault,
)

_JOINT_MODE = "joint_velocity"
_CARTESIAN_MODE = "cartesian_velocity"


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
        self._last_canonical: tuple[float, ...] | None = None
        self._last_warnings: tuple[str, ...] = ()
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
        self._last_canonical = None
        self._last_warnings = ()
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
        fault = state_fault(state)
        if fault is not None:
            return fault
        self._q_d = np.asarray(state.q, dtype=np.float64).copy()
        return None

    def apply(self, action: object, mode: str = "joint_velocity") -> HardwareFault | str | None:
        """Map one action through the selected mode and send the target.

        ``None`` means accepted (possibly with a non-terminal warning exposed by
        :meth:`last_warnings`), a string is a terminal invalid-action problem, and
        a :class:`HardwareFault` is a hardware failure. A Cartesian IK failure is
        not terminal: the previous target is held and ``last_warnings()`` reports
        ``"ik_failure"``.
        """
        self._last_canonical = None
        self._last_warnings = ()
        if mode not in (_JOINT_MODE, _CARTESIAN_MODE):
            return f"unsupported action mode {mode!r}"
        if action is None:
            return self._apply_joint(None)
        if mode == _CARTESIAN_MODE:
            return self._apply_cartesian(action)
        return self._apply_joint(action)

    def _apply_joint(self, action: object) -> HardwareFault | str | None:
        values, problem = droid.parse_action(action)
        if problem is not None:
            return problem
        state = self._arm.read()
        if isinstance(state, HardwareFault):
            return state
        fault = state_fault(state)
        if fault is not None:
            return fault
        q_d = self._target(state.q, values)
        if not droid.within_limits(q_d, self._settings.joint_margin_rad):
            return "action target is outside the DROID joint limits"
        fault = self._arm.set_target(q_d)
        if fault is not None:
            return fault
        self._q_d = q_d
        if values is None:
            return None
        fault = self._gripper.command(clip(values[droid.DOF], GRIPPER_MIN, GRIPPER_MAX))
        if fault is not None:
            return fault
        self._last_canonical = self._canonical_joint(values)
        return None

    def _apply_cartesian(self, action: object) -> HardwareFault | str | None:
        values, problem = droid.parse_cartesian_action(action)
        if problem is not None:
            return problem
        if values is None:
            return self._apply_joint(None)  # a null action holds in every mode
        state = self._arm.read()
        if isinstance(state, HardwareFault):
            return state
        fault = state_fault(state)
        if fault is not None:
            return fault
        q = np.asarray(state.q, dtype=np.float64)
        jacobian = self._arm.jacobian(q)
        if isinstance(jacobian, HardwareFault):
            return jacobian
        return self._commit_cartesian(q, jacobian, values)

    def _commit_cartesian(
        self, q: np.ndarray, jacobian: np.ndarray, values: tuple[float, ...]
    ) -> HardwareFault | str | None:
        """Solve the IK for the twist, then send the target like a joint action."""
        raw = np.asarray(values[: droid.CARTESIAN_DOF], dtype=np.float64).reshape(2, 3)
        if np.any(np.linalg.norm(raw, axis=1) > 1.0):
            self._normalizations += 1
        result = teleop.solve_cartesian_delta(q, jacobian, droid.cartesian_delta(values))
        dq = result.dq
        if dq is None:
            self._last_warnings = ("ik_failure",)
            return None
        q_d = q + dq
        if not droid.within_limits(q_d, self._settings.joint_margin_rad):
            return "action target is outside the DROID joint limits"
        fault = self._arm.set_target(q_d)
        if fault is not None:
            return fault
        self._q_d = q_d
        gripper = clip(values[droid.CARTESIAN_DOF], GRIPPER_MIN, GRIPPER_MAX)
        fault = self._gripper.command(gripper)
        if fault is not None:
            return fault
        self._last_canonical = tuple(float(value) for value in dq / droid.ACTION_SCALE) + (gripper,)
        return None

    def _canonical_joint(self, values: tuple[float, ...]) -> tuple[float, ...]:
        normalized = droid.normalize_velocity(np.asarray(values[: droid.DOF], dtype=np.float64))
        gripper = clip(values[droid.DOF], GRIPPER_MIN, GRIPPER_MAX)
        return tuple(float(value) for value in normalized) + (gripper,)

    def last_canonical_action(self) -> tuple[float, ...] | None:
        """Canonical joint-velocity 8-vector applied by the most recent accepted action.

        ``None`` before any action and after reset/hold/park, a null hold, or an
        IK failure (nothing was applied; the recorder writes the zero-joint action).
        """
        return self._last_canonical

    def last_warnings(self) -> tuple[str, ...]:
        """Non-terminal warnings of the most recent ``apply`` call (e.g. ``"ik_failure"``)."""
        return self._last_warnings

    def observe(self) -> Mapping[str, list[float]] | HardwareFault:
        """The M0 observation values from one fresh arm and gripper read."""
        state = self._arm.read()
        if isinstance(state, HardwareFault):
            return state
        fault = state_fault(state)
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
        return self._capture_images(full=False)

    def record_images(self) -> Mapping[str, np.ndarray] | HardwareFault:
        """One fresh RGB8 frame per camera at the record resolution (for the recorder)."""
        return self._capture_images(full=True)

    def _capture_images(self, *, full: bool) -> Mapping[str, np.ndarray] | HardwareFault:
        images: dict[str, np.ndarray] = {}
        sizes = self._settings.record_sizes if full else self._settings.camera_sizes
        for key, camera in self._cameras.items():
            frame = camera.read_full() if full else camera.read()
            if isinstance(frame, HardwareFault):
                return frame
            problem = frame_problem(key, frame, sizes.get(key))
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
