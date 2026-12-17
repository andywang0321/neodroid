"""Deterministic fake arm (``ArmPort``) used by the dev station and E2E tests."""

from __future__ import annotations

import unittest

import numpy as np
from artoo.droid import CONTROL_PERIOD_S, DOF, JOINT_LIMITS, JOINT_VEL_LIMITS, RESET_JOINTS
from artoo.hardware.contract import ArmState, CollisionThresholds, ImpedanceGains
from artoo.hardware.fake_arm import FAKE_JACOBIAN, MAX_STEP, TICK_NS, TRACKING_GAIN, FakeArm


def _connected() -> FakeArm:
    arm = FakeArm()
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
    return CollisionThresholds(
        lower_torque=(40.0,) * 7,
        upper_torque=(40.0,) * 7,
        lower_force=(40.0,) * 6,
        upper_force=(40.0,) * 6,
    )


def _impedance_arm() -> FakeArm:
    arm = _connected()
    assert arm.move_to(RESET_JOINTS, 0.1) is None
    assert arm.start_impedance(_gains()) is None
    return arm


class TestConnect(unittest.TestCase):
    def test_initial_pose_is_the_droid_reset_pose(self) -> None:
        np.testing.assert_array_equal(FakeArm().q, RESET_JOINTS)

    def test_calls_before_connect_are_connection_faults(self) -> None:
        arm = FakeArm()
        calls = (arm.read(), arm.recover(), arm.set_collision_behavior(_thresholds()), arm.stop_impedance())
        for fault in calls:
            self.assertEqual(fault.kind, "connection")

    def test_connect_is_idempotent_and_close_disconnects(self) -> None:
        arm = FakeArm()
        self.assertIsNone(arm.connect())
        self.assertIsNone(arm.connect())
        arm.close()
        self.assertFalse(arm.connected)
        self.assertFalse(arm.impedance)


class TestMoveTo(unittest.TestCase):
    def test_move_to_is_instant_clipped_and_recorded(self) -> None:
        arm = _connected()
        target = np.array(RESET_JOINTS)
        target[0] = 10.0
        self.assertIsNone(arm.move_to(target, 0.1))
        self.assertEqual(arm.q[0], JOINT_LIMITS[0][1])
        np.testing.assert_array_equal(arm.dq, np.zeros(DOF))
        np.testing.assert_array_equal(arm.last_move[0], arm.q)
        self.assertEqual(arm.last_move[1], 0.1)

    def test_bad_target_is_a_command_fault(self) -> None:
        arm = _connected()
        for target in (np.zeros(DOF - 1), np.array([np.nan] + [0.0] * (DOF - 1))):
            fault = arm.move_to(target, 0.1)
            self.assertEqual(fault.kind, "command")

    def test_bad_relative_dynamics_is_a_command_fault(self) -> None:
        arm = _connected()
        for factor in (0.0, -0.1, float("nan")):
            self.assertEqual(arm.move_to(RESET_JOINTS, factor).kind, "command")


class TestRead(unittest.TestCase):
    def test_read_advances_one_control_tick(self) -> None:
        arm = _connected()
        first = arm.read()
        self.assertIsInstance(first, ArmState)
        self.assertEqual(first.t_state_ns, TICK_NS)
        self.assertEqual(first.error_code, 0)
        second = arm.read()
        self.assertEqual(second.t_state_ns, 2 * TICK_NS)

    def test_hold_keeps_the_pose_and_zero_velocity(self) -> None:
        arm = _connected()
        state = arm.read()
        np.testing.assert_array_equal(state.q, RESET_JOINTS)
        np.testing.assert_array_equal(state.dq, np.zeros(DOF))

    def test_tracking_is_first_order_and_rate_limited(self) -> None:
        arm = _impedance_arm()
        target = arm.q.copy()
        target[0] += 0.1
        target[1] += 1.0
        assert arm.set_target(target) is None
        before = arm.q.copy()
        state = arm.read()
        expected = np.clip(TRACKING_GAIN * (target - before), -MAX_STEP, MAX_STEP)
        np.testing.assert_allclose(state.q, before + expected)
        np.testing.assert_allclose(state.dq, expected / CONTROL_PERIOD_S)
        self.assertAlmostEqual(state.dq[1], JOINT_VEL_LIMITS[1] * CONTROL_PERIOD_S / CONTROL_PERIOD_S)

    def test_tracking_converges_without_overshoot(self) -> None:
        arm = _impedance_arm()
        target = arm.q.copy()
        target[2] += 0.2
        assert arm.set_target(target) is None
        for _ in range(60):
            state = arm.read()
            self.assertIsInstance(state, ArmState)
        np.testing.assert_allclose(arm.q, target, atol=1e-9)

    def test_start_impedance_holds_the_measured_pose(self) -> None:
        arm = _connected()
        assert arm.move_to(RESET_JOINTS, 0.1) is None
        before = arm.q.copy()
        assert arm.start_impedance(_gains()) is None
        np.testing.assert_array_equal(arm.target, before)
        self.assertTrue(arm.impedance)


class TestSetTarget(unittest.TestCase):
    def test_set_target_before_impedance_is_a_command_fault(self) -> None:
        fault = _connected().set_target(RESET_JOINTS)
        self.assertEqual(fault.kind, "command")

    def test_bad_target_is_a_command_fault(self) -> None:
        arm = _impedance_arm()
        self.assertEqual(arm.set_target(np.zeros(DOF - 1)).kind, "command")
        self.assertEqual(arm.set_target(np.full(DOF, np.inf)).kind, "command")

    def test_out_of_range_target_is_clipped_to_the_limits(self) -> None:
        arm = _impedance_arm()
        target = np.array(RESET_JOINTS)
        target[0] = -10.0
        assert arm.set_target(target) is None
        self.assertEqual(arm.target[0], JOINT_LIMITS[0][0])


class TestImpedanceAndCollision(unittest.TestCase):
    def test_invalid_gains_are_a_command_fault(self) -> None:
        arm = _connected()
        bad = ImpedanceGains((1.0,) * 6, _gains().damping, _gains().cartesian_stiffness, _gains().cartesian_damping)
        fault = arm.start_impedance(bad)
        self.assertEqual(fault.kind, "command")
        self.assertFalse(arm.impedance)

    def test_stop_impedance_freezes_the_last_target(self) -> None:
        arm = _impedance_arm()
        target = arm.q.copy()
        target[3] += 0.05
        assert arm.set_target(target) is None
        assert arm.stop_impedance() is None
        self.assertFalse(arm.impedance)
        np.testing.assert_array_equal(arm.target, arm.q)

    def test_recover_drops_impedance(self) -> None:
        arm = _impedance_arm()
        self.assertIsNone(arm.recover())
        self.assertFalse(arm.impedance)

    def test_collision_thresholds_are_stored(self) -> None:
        arm = _connected()
        thresholds = _thresholds()
        self.assertIsNone(arm.set_collision_behavior(thresholds))
        self.assertIs(arm.collision_thresholds, thresholds)

    def test_invalid_collision_thresholds_are_a_command_fault(self) -> None:
        arm = _connected()
        bad = CollisionThresholds((40.0,) * 6, (40.0,) * 7, (40.0,) * 6, (40.0,) * 6)
        self.assertEqual(arm.set_collision_behavior(bad).kind, "command")
        self.assertIsNone(arm.collision_thresholds)


class TestJacobian(unittest.TestCase):
    def test_jacobian_is_the_constant_6x7_stand_in(self) -> None:
        arm = _connected()
        jacobian = arm.jacobian(RESET_JOINTS)
        self.assertEqual(jacobian.shape, (6, 7))
        np.testing.assert_array_equal(jacobian, FAKE_JACOBIAN)
        np.testing.assert_array_equal(jacobian[:6, :6], np.eye(6))
        np.testing.assert_array_equal(jacobian[:, 6], np.zeros(6))

    def test_a_caller_cannot_corrupt_the_shared_jacobian(self) -> None:
        arm = _connected()
        first = arm.jacobian(RESET_JOINTS)
        first[0, 0] = 99.0
        np.testing.assert_array_equal(arm.jacobian(RESET_JOINTS), FAKE_JACOBIAN)

    def test_jacobian_before_connect_is_a_connection_fault(self) -> None:
        self.assertEqual(FakeArm().jacobian(RESET_JOINTS).kind, "connection")

    def test_jacobian_rejects_a_bad_q(self) -> None:
        arm = _connected()
        for bad in (np.zeros(6), np.full(7, np.nan)):
            self.assertEqual(arm.jacobian(bad).kind, "command")
