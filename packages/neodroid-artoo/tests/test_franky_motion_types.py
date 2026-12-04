"""Regression coverage for franky's control-signal-type state machine.

``franky`` refuses to change the control-signal type while a motion owns the
1 kHz thread: a ``JointMotion`` (position control) while the impedance tracker
(torque control) is running raises ``InvalidMotionTypeException``. The
call-recording fake in ``test_franky_arm`` deliberately ignores that rule, so
this file drives ``FrankyArm`` against a fake that enforces it, including the
``stop()`` preemption that ``join_motion()`` re-raises.

This is the constraint behind ``HardwareStation.reset`` stopping the impedance
motion before the reset move; if either guarantee regresses, these tests fail.
"""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
from artoo.droid import RESET_JOINTS
from artoo.hardware.contract import ImpedanceGains
from artoo.hardware.franky_arm import FrankyArm

DOF = 7


class _FrankyError(Exception):
    """Base stand-in for ``franky.Exception``."""


class _ControlException(_FrankyError):
    """Raised by ``join_motion`` after a deliberate ``stop`` (preemption)."""


class _InvalidMotionTypeException(_FrankyError):
    """Raised when the control-signal type changes mid-control."""


class _NetworkException(_FrankyError):
    """Unused here; present so the backend's exception tuple is realistic."""


class _JointState:
    def __init__(self) -> None:
        self.position = np.array(RESET_JOINTS, dtype=float)
        self.velocity = np.zeros(DOF)


class _RobotState:
    def __init__(self) -> None:
        self.current_errors = "none"


class _JointReference:
    def __init__(self, q: object = None, dq: object = None, tau_ff: object = None) -> None:
        self.q = q
        self.dq = dq
        self.tau_ff = tau_ff


class _JointMotion:
    def __init__(self, target: object, relative_dynamics_factor: float = 1.0, **kwargs: object) -> None:
        self.target = np.asarray(target, dtype=float)
        self.relative_dynamics_factor = float(relative_dynamics_factor)


class _TorqueMotion:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.references: list[_JointReference] = []

    def set_reference(self, reference: _JointReference) -> None:
        self.references.append(reference)


class _Robot:
    """Models the two rules that matter: type locking and stop preemption."""

    def __init__(self, fci_hostname: str, **kwargs: object) -> None:
        self.fci_hostname = fci_hostname
        self.active: str | None = None
        self.relative_dynamics_factor = 0.05
        self.preempted = False
        self.stop_calls = 0
        self.collision: tuple | None = None
        self.joint_state = _JointState()
        self.state = _RobotState()

    def move(
        self,
        motion: object,
        asynchronous: bool = False,
        limit_rate: bool = False,
        cutoff_frequency: float = 100.0,
    ) -> None:
        if isinstance(motion, _TorqueMotion):
            if self.active == "position":
                raise _InvalidMotionTypeException("cannot change to torque control mid-motion")
            self.active = "torque"
            return
        if self.active == "torque":
            raise _InvalidMotionTypeException("cannot change to position control mid-motion")
        self.active = "position"
        self.active = None  # a synchronous JointMotion finishes inside move()

    def stop(self) -> None:
        self.stop_calls += 1
        if self.active is not None:
            self.preempted = True
        self.active = None

    def join_motion(self) -> bool:
        if self.preempted:
            self.preempted = False
            raise _ControlException("motion preempted by stop()")
        return True

    def recover_from_errors(self) -> bool:
        return True

    @property
    def has_errors(self) -> bool:
        return False

    @property
    def current_joint_state(self) -> _JointState:
        return self.joint_state

    def set_collision_behavior(self, *args: object) -> None:
        self.collision = args


def _franky_module() -> types.ModuleType:
    module = types.ModuleType("franky")
    module.Robot = _Robot
    module.JointMotion = _JointMotion
    module.JointImpedanceTrackingMotion = _TorqueMotion
    module.JointReference = _JointReference
    module.Exception = _FrankyError
    module.ControlException = _ControlException
    module.InvalidMotionTypeException = _InvalidMotionTypeException
    module.NetworkException = _NetworkException
    return module


def _gains() -> ImpedanceGains:
    return ImpedanceGains(
        stiffness=(40.0,) * DOF,
        damping=(4.0,) * DOF,
        cartesian_stiffness=(400.0,) * 6,
        cartesian_damping=(37.0,) * 6,
    )


@patch.dict(sys.modules, {"franky": _franky_module()})
class TestFrankyMotionTypes(unittest.TestCase):
    def _arm(self) -> FrankyArm:
        arm = FrankyArm("172.16.0.2")
        self.assertIsNone(arm.connect())
        self.addCleanup(arm.close)
        return arm

    def _robot(self, arm: FrankyArm) -> _Robot:
        robot = arm._robot  # the real backend owns it; tests may inspect it
        assert isinstance(robot, _Robot)
        return robot

    def test_connect_pins_the_robot_dynamics_factor(self) -> None:
        arm = self._arm()
        self.assertEqual(self._robot(arm).relative_dynamics_factor, 1.0)

    def test_move_to_while_impedance_runs_is_a_command_fault(self) -> None:
        arm = self._arm()
        self.assertIsNone(arm.start_impedance(_gains()))
        fault = arm.move_to(RESET_JOINTS, 0.1)
        self.assertIsNotNone(fault)
        self.assertEqual(fault.kind, "command")

    def test_stop_before_start_is_a_noop(self) -> None:
        arm = self._arm()
        self.assertIsNone(arm.stop_impedance())
        self.assertEqual(self._robot(arm).stop_calls, 0)

    def test_stop_preempts_and_the_reset_sequence_then_completes(self) -> None:
        arm = self._arm()
        self.assertIsNone(arm.start_impedance(_gains()))
        self.assertIsNone(arm.stop_impedance())  # tolerates join_motion's ControlException
        self.assertIsNone(arm.move_to(RESET_JOINTS, 0.1))
        self.assertIsNone(arm.start_impedance(_gains()))
        self.assertEqual(self._robot(arm).stop_calls, 1)

    def test_motion_type_switch_is_allowed_after_a_synchronous_move(self) -> None:
        arm = self._arm()
        self.assertIsNone(arm.move_to(RESET_JOINTS, 0.1))
        self.assertIsNone(arm.start_impedance(_gains()))
        self.assertIsNone(arm.stop_impedance())


if __name__ == "__main__":
    unittest.main()
