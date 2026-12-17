"""Deterministic fake arm (``ArmPort``) for the dev machine and E2E tests.

The plant is pure: no wall clock, no sleeps, no randomness.  ``read()`` advances
the arm by exactly one 1/15 s DROID control tick, so the same call sequence
always produces the same joint states and timestamps.  It is a first-order
tracker toward the last target, rate limited to the Panda's joint velocity
limits per tick (M0's ``MockArm`` uses a similar plant).

Expected misuse (calls before ``connect``, bad gains, bad joint vectors) is a
:class:`HardwareFault` value, never an exception, in the style of the frozen
``artoo.hardware.contract``.
"""

from __future__ import annotations

import numpy as np

from artoo.droid import CONTROL_PERIOD_S, DOF, JOINT_LIMITS, JOINT_VEL_LIMITS, RESET_JOINTS
from artoo.hardware.contract import ArmState, CollisionThresholds, HardwareFault, ImpedanceGains

#: Fraction of the remaining joint error removed per tick (first-order plant).
TRACKING_GAIN = 0.4
#: Synthetic timestamps advance by exactly one DROID control period per read.
TICK_NS = int(round(CONTROL_PERIOD_S * 1e9))
#: Largest joint motion per tick [rad] allowed by the Panda velocity limits.
MAX_STEP = JOINT_VEL_LIMITS * CONTROL_PERIOD_S
#: Joint limits as a pair of broadcastable arrays.
_LOWER = JOINT_LIMITS[:, 0]
_UPPER = JOINT_LIMITS[:, 1]
#: The fake plant has no kinematics: a constant, well-conditioned 6x7 stand-in
#: (``[I6; 0]``) so the full station can exercise the Cartesian path on a dev box.
FAKE_JACOBIAN = np.zeros((6, DOF), dtype=np.float64)
FAKE_JACOBIAN[:6, :6] = np.eye(6)


class FakeArm:
    """A deterministic first-order arm behind the frozen :class:`ArmPort`."""

    def __init__(self) -> None:
        self.q: np.ndarray = np.array(RESET_JOINTS, dtype=np.float64)
        self.dq: np.ndarray = np.zeros(DOF, dtype=np.float64)
        self.target: np.ndarray = np.array(RESET_JOINTS, dtype=np.float64)
        self.connected = False
        self.impedance = False
        self.gains: ImpedanceGains | None = None
        self.collision_thresholds: CollisionThresholds | None = None
        self.last_move: tuple[np.ndarray, float] | None = None
        self.ticks = 0

    def connect(self) -> HardwareFault | None:
        """Mark the arm connected; connecting twice is harmless."""
        self.connected = True
        return None

    def close(self) -> None:
        """Forget the connection and switch impedance control off."""
        self.connected = False
        self.impedance = False

    def read(self) -> ArmState | HardwareFault:
        """Advance one 1/15 s tick and return the resulting joint state."""
        fault = self._require_connected("read")
        if fault is not None:
            return fault
        self.ticks += 1
        delta = np.clip(TRACKING_GAIN * (self.target - self.q), -MAX_STEP, MAX_STEP)
        self.q = self.q + delta
        self.dq = delta / CONTROL_PERIOD_S
        return ArmState(q=self.q.copy(), dq=self.dq.copy(), t_state_ns=self.ticks * TICK_NS, error_code=0)

    def jacobian(self, q: np.ndarray) -> np.ndarray | HardwareFault:
        """The constant fake 6x7 zero Jacobian (``[I6; 0]``), ``[linear; angular]``."""
        fault = self._require_connected("jacobian")
        if fault is not None:
            return fault
        problem = _joint_problem(np.asarray(q, dtype=np.float64), "jacobian q")
        if problem is not None:
            return HardwareFault(kind="command", message=problem)
        return FAKE_JACOBIAN.copy()

    def recover(self) -> HardwareFault | None:
        """Drop impedance control and hold the measured pose."""
        fault = self._require_connected("recover")
        if fault is not None:
            return fault
        self.impedance = False
        self.target = self.q.copy()
        return None

    def set_collision_behavior(self, thresholds: CollisionThresholds) -> HardwareFault | None:
        """Record the DROID collision thresholds after validating them."""
        fault = self._require_connected("set_collision_behavior")
        if fault is not None:
            return fault
        problems = thresholds.problems()
        if problems:
            return HardwareFault(kind="command", message="; ".join(problems))
        self.collision_thresholds = thresholds
        return None

    def move_to(self, q: np.ndarray, relative_dynamics: float) -> HardwareFault | None:
        """Move to ``q`` instantly, clipped to the joint limits, and record the move."""
        fault = self._require_connected("move_to")
        if fault is not None:
            return fault
        target = np.asarray(q, dtype=np.float64)
        problem = _joint_problem(target, "move_to target")
        if problem is not None:
            return HardwareFault(kind="command", message=problem)
        if not np.isfinite(relative_dynamics) or relative_dynamics <= 0.0:
            return HardwareFault(kind="command", message="relative_dynamics must be finite and positive")
        self.q = np.clip(target, _LOWER, _UPPER)
        self.target = self.q.copy()
        self.dq = np.zeros(DOF, dtype=np.float64)
        self.last_move = (self.q.copy(), float(relative_dynamics))
        return None

    def start_impedance(self, gains: ImpedanceGains) -> HardwareFault | None:
        """Enable joint impedance control and hold the measured pose until the first target."""
        fault = self._require_connected("start_impedance")
        if fault is not None:
            return fault
        problems = gains.problems()
        if problems:
            return HardwareFault(kind="command", message="; ".join(problems))
        self.gains = gains
        self.impedance = True
        self.target = self.q.copy()
        return None

    def set_target(self, q_d: np.ndarray) -> HardwareFault | None:
        """Set the impedance reference; the plant tracks it over the next reads."""
        fault = self._require_connected("set_target")
        if fault is not None:
            return fault
        if not self.impedance:
            return HardwareFault(kind="command", message="set_target called before start_impedance")
        target = np.asarray(q_d, dtype=np.float64)
        problem = _joint_problem(target, "joint target")
        if problem is not None:
            return HardwareFault(kind="command", message=problem)
        self.target = np.clip(target, _LOWER, _UPPER)
        return None

    def stop_impedance(self) -> HardwareFault | None:
        """Disable impedance control after freezing the target at the measured pose."""
        fault = self._require_connected("stop_impedance")
        if fault is not None:
            return fault
        if self.impedance:
            self.target = self.q.copy()
        self.impedance = False
        return None

    def _require_connected(self, operation: str) -> HardwareFault | None:
        if self.connected:
            return None
        return HardwareFault(kind="connection", message=f"{operation} called before connect")


def _joint_problem(values: np.ndarray, name: str) -> str | None:
    """Return why ``values`` is not a finite 7-vector, or ``None`` when it is."""
    if values.shape != (DOF,):
        return f"{name} must have shape ({DOF},), got {values.shape}"
    if not np.all(np.isfinite(values)):
        return f"{name} must be finite"
    return None
