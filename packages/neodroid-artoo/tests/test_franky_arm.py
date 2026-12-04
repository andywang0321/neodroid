"""The franky-backed ``ArmPort``, tested against a fake ``franky`` module.

The dev machine has no franky or robot: the tests inject a stand-in module
through ``sys.modules`` and assert the exact franky calls and kwargs.
"""

from __future__ import annotations

import sys
import types
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
from artoo.droid import DOF, RESET_JOINTS
from artoo.hardware.contract import ArmState, CollisionThresholds, ImpedanceGains
from artoo.hardware.franky_arm import FrankyArm

_IP = "172.16.0.2"
_EXCEPTION_NAMES = ("NetworkException", "ControlException", "IncompatibleVersionException")


class FakeFranky:
    """A stand-in franky wheel: one module with mock factories and exception classes."""

    def __init__(self) -> None:
        self.motion = MagicMock()
        self.reference = MagicMock()
        self.exceptions: dict[str, type[BaseException]] = {"Exception": type("Exception", (RuntimeError,), {})}
        for name in _EXCEPTION_NAMES:
            self.exceptions[name] = type(name, (self.exceptions["Exception"],), {})
        module = types.ModuleType("franky")
        for name, cls in self.exceptions.items():
            setattr(module, name, cls)
        module.Robot = MagicMock()
        module.JointMotion = MagicMock()
        module.JointReference = MagicMock(return_value=self.reference)
        module.JointImpedanceTrackingMotion = MagicMock(return_value=self.motion)
        self.module = module

    def error(self, name: str) -> BaseException:
        return self.exceptions[name]("boom")


def _robot(has_errors: Any = False) -> MagicMock:
    robot = MagicMock()
    robot.has_errors = has_errors
    robot.current_joint_state = types.SimpleNamespace(
        position=np.asarray(RESET_JOINTS, dtype=np.float64), velocity=np.ones(DOF, dtype=np.float64)
    )
    robot.state = types.SimpleNamespace(current_errors="")
    robot.recover_from_errors.return_value = True
    return robot


def _backend(robot: MagicMock | None = None) -> FakeFranky:
    fake = FakeFranky()
    fake.module.Robot.return_value = robot if robot is not None else _robot()
    return fake


def _connect(fake: FakeFranky) -> FrankyArm:
    with patch.dict(sys.modules, {"franky": fake.module}):
        arm = FrankyArm(ip=_IP)
        assert arm.connect() is None
    return arm


def _gains() -> ImpedanceGains:
    return ImpedanceGains(
        stiffness=(40.0, 30.0, 50.0, 25.0, 35.0, 25.0, 10.0),
        damping=(4.0, 6.0, 5.0, 5.0, 3.0, 2.0, 1.0),
        cartesian_stiffness=(400.0, 400.0, 400.0, 15.0, 15.0, 15.0),
        cartesian_damping=(37.0, 37.0, 37.0, 2.0, 2.0, 2.0),
    )


def _thresholds() -> CollisionThresholds:
    return CollisionThresholds((40.0,) * 7, (40.0,) * 7, (40.0,) * 6, (40.0,) * 6)


class TestLazyImport(unittest.TestCase):
    def test_importing_the_backend_does_not_import_franky(self) -> None:
        self.assertNotIn("franky", sys.modules)


class TestConnect(unittest.TestCase):
    def test_connect_constructs_the_robot_with_the_fci_ip_once(self) -> None:
        fake = _backend()
        with patch.dict(sys.modules, {"franky": fake.module}):
            arm = FrankyArm(ip=_IP)
            self.assertIsNone(arm.connect())
            self.assertIsNone(arm.connect())
        fake.module.Robot.assert_called_once_with(_IP)

    def test_missing_franky_wheel_is_an_unsupported_fault(self) -> None:
        with patch.dict(sys.modules, {"franky": None}):
            fault = FrankyArm(ip=_IP).connect()
        self.assertEqual(fault.kind, "unsupported")
        self.assertIn("franky is not installed", fault.message)

    def test_connect_exceptions_are_faults_not_raises(self) -> None:
        for name, kind in (("NetworkException", "connection"), ("IncompatibleVersionException", "unsupported")):
            fake = _backend()
            fake.module.Robot.side_effect = fake.error(name)
            with patch.dict(sys.modules, {"franky": fake.module}):
                fault = FrankyArm(ip=_IP).connect()
            self.assertEqual(fault.kind, kind)
            self.assertIn(name, fault.message)


class TestRead(unittest.TestCase):
    def test_read_returns_the_measured_state(self) -> None:
        robot = _robot()
        arm = _connect(_backend(robot))
        state = arm.read()
        self.assertIsInstance(state, ArmState)
        np.testing.assert_array_equal(state.q, RESET_JOINTS)
        np.testing.assert_array_equal(state.dq, np.ones(DOF))
        self.assertEqual(state.error_code, 0)
        self.assertIsNone(state.error_message)

    def test_has_errors_method_or_property_are_both_supported(self) -> None:
        robot = _robot()
        robot.has_errors = MagicMock(return_value=False)
        state = _connect(_backend(robot)).read()
        self.assertEqual(state.error_code, 0)
        robot.has_errors.assert_called_once_with()

    def test_error_flag_becomes_a_nonzero_error_code(self) -> None:
        robot = _robot(has_errors=True)
        robot.state = types.SimpleNamespace(current_errors=types.SimpleNamespace(joint_reflex=True))
        state = _connect(_backend(robot)).read()
        self.assertEqual(state.error_code, 1)
        self.assertIn("joint_reflex", state.error_message)

    def test_read_exceptions_are_faults_not_raises(self) -> None:
        fake = _backend()
        error = fake.error("NetworkException")

        class RaisingRobot:
            @property
            def current_joint_state(self) -> Any:
                raise error

        fake.module.Robot.return_value = RaisingRobot()
        with patch.dict(sys.modules, {"franky": fake.module}):
            arm = FrankyArm(ip=_IP)
            assert arm.connect() is None
        self.assertEqual(arm.read().kind, "connection")

    def test_read_before_connect_is_a_connection_fault(self) -> None:
        self.assertEqual(FrankyArm(ip=_IP).read().kind, "connection")


class TestRecover(unittest.TestCase):
    def test_recover_success_returns_none(self) -> None:
        robot = _robot()
        self.assertIsNone(_connect(_backend(robot)).recover())
        robot.recover_from_errors.assert_called_once_with()

    def test_unrecovered_robot_is_a_reflex_fault(self) -> None:
        robot = _robot()
        robot.recover_from_errors.return_value = False
        self.assertEqual(_connect(_backend(robot)).recover().kind, "reflex")


class TestCollisionBehavior(unittest.TestCase):
    def test_thresholds_are_forwarded_positionally(self) -> None:
        robot = _robot()
        thresholds = _thresholds()
        self.assertIsNone(_connect(_backend(robot)).set_collision_behavior(thresholds))
        for actual, expected in zip(
            robot.set_collision_behavior.call_args.args,
            (thresholds.lower_torque, thresholds.upper_torque, thresholds.lower_force, thresholds.upper_force),
        ):
            np.testing.assert_array_equal(actual, np.asarray(expected))

    def test_invalid_thresholds_are_a_command_fault_before_franky(self) -> None:
        robot = _robot()
        bad = CollisionThresholds((40.0,) * 6, (40.0,) * 7, (40.0,) * 6, (40.0,) * 6)
        self.assertEqual(_connect(_backend(robot)).set_collision_behavior(bad).kind, "command")
        robot.set_collision_behavior.assert_not_called()


class TestMoveTo(unittest.TestCase):
    def test_reset_move_uses_joint_motion_at_the_relative_dynamics(self) -> None:
        fake = _backend()
        robot = fake.module.Robot.return_value
        self.assertIsNone(_connect(fake).move_to(RESET_JOINTS, 0.1))
        np.testing.assert_array_equal(fake.module.JointMotion.call_args.args[0], RESET_JOINTS)
        self.assertEqual(fake.module.JointMotion.call_args.kwargs, {"relative_dynamics_factor": 0.1})
        robot.move.assert_called_once_with(fake.module.JointMotion.return_value)

    def test_bad_targets_are_command_faults_before_franky(self) -> None:
        fake = _backend()
        arm = _connect(fake)
        self.assertEqual(arm.move_to(np.zeros(DOF - 1), 0.1).kind, "command")
        self.assertEqual(arm.move_to(RESET_JOINTS, 0.0).kind, "command")
        fake.module.JointMotion.assert_not_called()

    def test_network_exception_on_move_is_a_connection_fault(self) -> None:
        fake = _backend()
        fake.module.Robot.return_value.move.side_effect = fake.error("NetworkException")
        self.assertEqual(_connect(fake).move_to(RESET_JOINTS, 0.1).kind, "connection")


class TestStartImpedance(unittest.TestCase):
    def test_motion_is_started_with_droid_kwargs(self) -> None:
        fake = _backend()
        gains = _gains()
        self.assertIsNone(_connect(fake).start_impedance(gains))
        kwargs = fake.module.JointImpedanceTrackingMotion.call_args.kwargs
        np.testing.assert_array_equal(kwargs["stiffness"], np.asarray(gains.stiffness))
        np.testing.assert_array_equal(kwargs["damping"], np.asarray(gains.damping))
        np.testing.assert_array_equal(kwargs["cartesian_stiffness"], np.asarray(gains.cartesian_stiffness))
        np.testing.assert_array_equal(kwargs["cartesian_damping"], np.asarray(gains.cartesian_damping))
        self.assertTrue(kwargs["compensate_coriolis"])
        fake.module.Robot.return_value.move.assert_called_once_with(
            fake.motion, asynchronous=True, limit_rate=True, cutoff_frequency=100.0
        )

    def test_invalid_gains_are_a_command_fault_before_franky(self) -> None:
        fake = _backend()
        bad = ImpedanceGains((1.0,) * 6, _gains().damping, _gains().cartesian_stiffness, _gains().cartesian_damping)
        self.assertEqual(_connect(fake).start_impedance(bad).kind, "command")
        fake.module.JointImpedanceTrackingMotion.assert_not_called()

    def test_control_exception_is_a_reflex_fault(self) -> None:
        fake = _backend()
        fake.module.JointImpedanceTrackingMotion.side_effect = fake.error("ControlException")
        self.assertEqual(_connect(fake).start_impedance(_gains()).kind, "reflex")

    def test_start_impedance_before_connect_is_a_connection_fault(self) -> None:
        self.assertEqual(FrankyArm(ip=_IP).start_impedance(_gains()).kind, "connection")


class TestSetTarget(unittest.TestCase):
    def test_reference_is_published_with_the_joint_target(self) -> None:
        fake = _backend()
        arm = _connect(fake)
        assert arm.start_impedance(_gains()) is None
        target = np.array(RESET_JOINTS)
        target[0] += 0.2
        self.assertIsNone(arm.set_target(target))
        np.testing.assert_array_equal(fake.module.JointReference.call_args.kwargs["q"], target)
        fake.motion.set_reference.assert_called_once_with(fake.reference)

    def test_set_target_before_start_is_a_command_fault(self) -> None:
        fake = _backend()
        self.assertEqual(_connect(fake).set_target(RESET_JOINTS).kind, "command")

    def test_bad_target_is_a_command_fault(self) -> None:
        fake = _backend()
        arm = _connect(fake)
        assert arm.start_impedance(_gains()) is None
        self.assertEqual(arm.set_target(np.zeros(DOF - 1)).kind, "command")
        fake.motion.set_reference.assert_not_called()

    def test_network_exception_is_a_connection_fault(self) -> None:
        fake = _backend()
        arm = _connect(fake)
        assert arm.start_impedance(_gains()) is None
        fake.motion.set_reference.side_effect = fake.error("NetworkException")
        self.assertEqual(arm.set_target(RESET_JOINTS).kind, "connection")


class TestStopImpedance(unittest.TestCase):
    def test_stop_and_join_are_called(self) -> None:
        fake = _backend()
        robot = fake.module.Robot.return_value
        arm = _connect(fake)
        assert arm.start_impedance(_gains()) is None
        self.assertIsNone(arm.stop_impedance())
        robot.stop.assert_called_once_with()
        robot.join_motion.assert_called_once_with()

    def test_preemption_on_join_is_tolerated(self) -> None:
        fake = _backend()
        arm = _connect(fake)
        assert arm.start_impedance(_gains()) is None
        fake.module.Robot.return_value.join_motion.side_effect = fake.error("ControlException")
        self.assertIsNone(arm.stop_impedance())

    def test_network_exception_on_stop_is_a_connection_fault(self) -> None:
        fake = _backend()
        arm = _connect(fake)
        assert arm.start_impedance(_gains()) is None
        fake.module.Robot.return_value.stop.side_effect = fake.error("NetworkException")
        self.assertEqual(arm.stop_impedance().kind, "connection")  # type: ignore[union-attr]

    def test_close_stops_the_motion_and_disconnects(self) -> None:
        fake = _backend()
        robot = fake.module.Robot.return_value
        arm = _connect(fake)
        assert arm.start_impedance(_gains()) is None
        arm.close()
        robot.stop.assert_called_once_with()
        self.assertEqual(arm.read().kind, "connection")
