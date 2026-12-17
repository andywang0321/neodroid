"""The real Franka Panda arm behind the frozen :class:`ArmPort`, via ``franky``.

``franky`` is lazily imported in :meth:`FrankyArm.connect`; a missing wheel is an
``unsupported`` fault, not a traceback. The controller is DROID's: a
``JointImpedanceTrackingMotion`` started through ``Robot.move`` with
``limit_rate=True`` and ``cutoff_frequency=100``, and a ``JointReference``
published every tick (ZOH). Expected failures are :class:`HardwareFault` values:
network/protocol/realtime are ``connection``, a preempted control loop is
``reflex``, rejected commands are ``command``, and a mismatched franky wheel or
model is ``unsupported``.
"""

from __future__ import annotations

import importlib
import time
from typing import Any

import numpy as np

from artoo.droid import DOF
from artoo.hardware.contract import CARTESIAN_DOF, ArmState, CollisionThresholds, HardwareFault, ImpedanceGains

#: Every exception franky 2.1 registers, across libfranka server versions.
_EXCEPTION_NAMES = (
    "Exception",
    "CommandException",
    "ControlException",
    "GripperException",
    "IncompatibleVersionException",
    "InvalidMotionTypeException",
    "InvalidOperationException",
    "ModelException",
    "MotionReuseException",
    "NetworkException",
    "ProtocolException",
    "ReactionRecursionException",
    "RealtimeException",
    "TorqueSignalTimeoutException",
)

#: Mapping from the franky/libfranka exception class to the frozen fault kind.
_FAULT_KINDS = {
    "NetworkException": "connection",
    "ProtocolException": "connection",
    "RealtimeException": "connection",
    "TorqueSignalTimeoutException": "connection",
    "ControlException": "reflex",
    "IncompatibleVersionException": "unsupported",
    "ModelException": "unsupported",
}


class FrankyArm:
    """The ``ArmPort`` implementation that owns a real Franka Panda."""

    def __init__(self, ip: str) -> None:
        self._ip = ip
        self._franky: Any = None
        self._robot: Any = None
        self._motion: Any = None

    def connect(self) -> HardwareFault | None:
        """Import ``franky`` and connect to the robot; idempotent."""
        if self._robot is not None:
            return None
        try:
            franky = importlib.import_module("franky")
        except ImportError as exc:
            return HardwareFault(kind="unsupported", message=f"franky is not installed: {exc}")
        self._franky = franky
        try:
            robot = franky.Robot(self._ip)
        except _franky_errors(franky) as exc:
            return _fault("connect", exc)
        # franky multiplies the robot factor with each motion's factor. Pin the
        # robot layer to 1.0 so the station's reset factor is the absolute
        # fraction it claims to be (the default 0.05 would make it 20x slower).
        robot.relative_dynamics_factor = 1.0
        self._robot = robot
        return None

    def close(self) -> None:
        """Stop and join any running motion, then drop the robot (destructor closes FCI)."""
        if self._robot is None:
            return
        self.stop_impedance()
        self._robot = None
        self._motion = None

    def read(self) -> ArmState | HardwareFault:
        """Read the measured joint state and the robot error flag."""
        fault = self._connection_fault("read")
        if fault is not None:
            return fault
        robot, franky = self._robot, self._franky
        try:
            joint_state = robot.current_joint_state
            q = np.asarray(joint_state.position, dtype=np.float64)
            dq = np.asarray(joint_state.velocity, dtype=np.float64)
            has_errors = _robot_has_errors(robot)
            error_message = repr(robot.state.current_errors) if has_errors else None
            t_state_ns = time.monotonic_ns()
        except _franky_errors(franky) as exc:
            return _fault("read", exc)
        return ArmState(q=q, dq=dq, t_state_ns=t_state_ns, error_code=int(has_errors), error_message=error_message)

    def jacobian(self, q: np.ndarray) -> np.ndarray | HardwareFault:
        """Base-frame 6x7 zero Jacobian at the flange origin, ``[linear; angular]``."""
        fault = self._connection_fault("jacobian")
        if fault is not None:
            return fault
        joint_positions = np.asarray(q, dtype=np.float64)
        problem = _joint_problem(joint_positions, "jacobian q")
        if problem is not None:
            return HardwareFault(kind="command", message=problem)
        robot, franky = self._robot, self._franky
        try:
            # franky 2.1: zero_jacobian(frame, q, F_T_EE, EE_T_K); identity affines keep the flange origin.
            raw = robot.model.zero_jacobian(franky.Frame.Flange, joint_positions, franky.Affine(), franky.Affine())
        except _franky_errors(franky) as exc:
            return _fault("jacobian", exc)
        except (AttributeError, TypeError) as exc:
            return HardwareFault(kind="unsupported", message=f"jacobian failed: {type(exc).__name__}: {exc}")
        return _as_jacobian(raw)

    def recover(self) -> HardwareFault | None:
        """Run franky's automatic error recovery (required before moving after a reflex)."""
        fault = self._connection_fault("recover")
        if fault is not None:
            return fault
        robot, franky = self._robot, self._franky
        self._motion = None
        try:
            recovered = bool(robot.recover_from_errors())
        except _franky_errors(franky) as exc:
            return _fault("recover", exc)
        if not recovered:
            return HardwareFault(kind="reflex", message="recover_from_errors() failed: robot still has errors")
        return None

    def set_collision_behavior(self, thresholds: CollisionThresholds) -> HardwareFault | None:
        """Set DROID's 40 Nm / 40 N collision thresholds (all values per joint/axis)."""
        fault = self._connection_fault("set_collision_behavior")
        if fault is not None:
            return fault
        problems = thresholds.problems()
        if problems:
            return HardwareFault(kind="command", message="; ".join(problems))
        robot, franky = self._robot, self._franky
        try:
            robot.set_collision_behavior(
                np.asarray(thresholds.lower_torque, dtype=np.float64),
                np.asarray(thresholds.upper_torque, dtype=np.float64),
                np.asarray(thresholds.lower_force, dtype=np.float64),
                np.asarray(thresholds.upper_force, dtype=np.float64),
            )
        except _franky_errors(franky) as exc:
            return _fault("set_collision_behavior", exc)
        return None

    def move_to(self, q: np.ndarray, relative_dynamics: float) -> HardwareFault | None:
        """Joint-move to ``q`` synchronously at ``relative_dynamics`` (used for reset)."""
        fault = self._connection_fault("move_to")
        if fault is not None:
            return fault
        target = np.asarray(q, dtype=np.float64)
        problem = _joint_problem(target, "move_to target")
        if problem is not None:
            return HardwareFault(kind="command", message=problem)
        if not np.isfinite(relative_dynamics) or relative_dynamics <= 0.0:
            return HardwareFault(kind="command", message="relative_dynamics must be finite and positive")
        robot, franky = self._robot, self._franky
        try:
            motion = franky.JointMotion(target, relative_dynamics_factor=float(relative_dynamics))
            robot.move(motion)
        except _franky_errors(franky) as exc:
            return _fault("move_to", exc)
        return None

    def start_impedance(self, gains: ImpedanceGains) -> HardwareFault | None:
        """Start DROID's joint impedance tracking motion with the given gains."""
        fault = self._connection_fault("start_impedance")
        if fault is not None:
            return fault
        problems = gains.problems()
        if problems:
            return HardwareFault(kind="command", message="; ".join(problems))
        robot, franky = self._robot, self._franky
        try:
            motion = franky.JointImpedanceTrackingMotion(
                stiffness=np.asarray(gains.stiffness, dtype=np.float64),
                damping=np.asarray(gains.damping, dtype=np.float64),
                cartesian_stiffness=np.asarray(gains.cartesian_stiffness, dtype=np.float64),
                cartesian_damping=np.asarray(gains.cartesian_damping, dtype=np.float64),
                compensate_coriolis=True,
            )
            robot.move(motion, asynchronous=True, limit_rate=True, cutoff_frequency=100.0)
        except _franky_errors(franky) as exc:
            return _fault("start_impedance", exc)
        self._motion = motion
        return None

    def set_target(self, q_d: np.ndarray) -> HardwareFault | None:
        """Publish the next absolute joint target to the running tracking motion."""
        fault = self._connection_fault("set_target")
        if fault is not None:
            return fault
        if self._motion is None:
            return HardwareFault(kind="command", message="set_target called before start_impedance")
        target = np.asarray(q_d, dtype=np.float64)
        problem = _joint_problem(target, "joint target")
        if problem is not None:
            return HardwareFault(kind="command", message=problem)
        franky = self._franky
        try:
            self._motion.set_reference(franky.JointReference(q=target))
        except _franky_errors(franky) as exc:
            return _fault("set_target", exc)
        return None

    def stop_impedance(self) -> HardwareFault | None:
        """Stop and join the impedance motion; a preempted control thread is expected."""
        fault = self._connection_fault("stop_impedance")
        if fault is not None:
            return fault
        if self._motion is None:
            return None
        robot, franky = self._robot, self._franky
        errors = _franky_errors(franky)
        try:
            robot.stop()
        except errors as exc:
            self._motion = None
            return _fault("stop_impedance", exc)
        try:
            robot.join_motion()
        except _control_exceptions(franky):
            pass  # stop() preempts the control loop; join re-raises that expected exception
        except errors as exc:
            self._motion = None
            return _fault("stop_impedance", exc)
        self._motion = None
        return None

    def _connection_fault(self, operation: str) -> HardwareFault | None:
        if self._robot is not None and self._franky is not None:
            return None
        return HardwareFault(kind="connection", message=f"{operation} called before connect")


def _franky_errors(franky: Any) -> tuple[type[BaseException], ...]:
    """The franky exception classes present in this wheel version."""
    found = (getattr(franky, name, None) for name in _EXCEPTION_NAMES)
    return tuple(cls for cls in found if isinstance(cls, type))


def _control_exceptions(franky: Any) -> tuple[type[BaseException], ...]:
    """The expected preemption exception of a deliberate ``stop()``, when available."""
    cls = getattr(franky, "ControlException", None)
    return (cls,) if isinstance(cls, type) else ()


def _fault_kind(exc: BaseException) -> str:
    for cls in type(exc).__mro__:
        kind = _FAULT_KINDS.get(cls.__name__)
        if kind is not None:
            return kind
    return "command"


def _fault(operation: str, exc: BaseException) -> HardwareFault:
    return HardwareFault(kind=_fault_kind(exc), message=f"{operation} failed: {type(exc).__name__}: {exc}")


def _robot_has_errors(robot: Any) -> bool:
    """``has_errors`` is a property in franky 2.1; accept a callable too."""
    value = robot.has_errors
    return bool(value() if callable(value) else value)


def _joint_problem(values: np.ndarray, name: str) -> str | None:
    if values.shape != (DOF,):
        return f"{name} must have shape ({DOF},), got {values.shape}"
    if not np.all(np.isfinite(values)):
        return f"{name} must be finite"
    return None


def _as_jacobian(raw: Any) -> np.ndarray | HardwareFault:
    """Franky's 6x7 (or column-major 42-vector) Jacobian as row-major 6x7."""
    jacobian = np.asarray(raw, dtype=np.float64)
    if jacobian.shape == (DOF, CARTESIAN_DOF):
        jacobian = jacobian.T
    elif jacobian.size == DOF * CARTESIAN_DOF:
        jacobian = jacobian.reshape((CARTESIAN_DOF, DOF), order="F")
    if jacobian.shape != (CARTESIAN_DOF, DOF) or not np.all(np.isfinite(jacobian)):
        return HardwareFault(kind="command", message=f"franky returned an invalid Jacobian: shape {np.shape(raw)}")
    return jacobian
