"""The hardware station's ``cartesian_velocity`` path, canonical action and warnings.

A fake arm with a scripted 6x7 Jacobian stands in for the real Franka; the
station is the real :class:`HardwareStation`, the gripper and cameras are the
local doubles. No hardware.
"""

from __future__ import annotations

import unittest

import numpy as np
from artoo import droid
from artoo.cli import station_settings
from artoo.config import POLICY_CAMERA_KEYS
from artoo.hardware.contract import HardwareFault
from artoo.station import HardwareStation

from tests.doubles import LocalArm, LocalCamera, LocalGripper, station_config

IDENTITY_J = np.zeros((6, 7))
IDENTITY_J[:6, :6] = np.eye(6)


class JacobianArm(LocalArm):
    """A :class:`LocalArm` with a scripted 6x7 Jacobian and the q values it saw."""

    def __init__(self, q: np.ndarray | None = None, jacobian: np.ndarray | None = None) -> None:
        super().__init__(q)
        self.jacobian_matrix = IDENTITY_J.copy() if jacobian is None else np.array(jacobian, dtype=np.float64)
        self.jacobian_fault: HardwareFault | None = None
        self.jacobian_qs: list[np.ndarray] = []

    def jacobian(self, q: np.ndarray) -> np.ndarray | HardwareFault:
        self.jacobian_qs.append(np.asarray(q, dtype=np.float64).copy())
        if self.jacobian_fault is not None:
            return self.jacobian_fault
        return self.jacobian_matrix.copy()


def cartesian_station(
    q: np.ndarray | None = None, jacobian: np.ndarray | None = None
) -> tuple[HardwareStation, JacobianArm, LocalGripper]:
    """A held station whose arm is at ``q`` (DROID's reset pose by default)."""
    arm = JacobianArm(q=q, jacobian=jacobian)
    cameras = {key: LocalCamera() for key in POLICY_CAMERA_KEYS}
    for camera in cameras.values():
        camera.open()
    gripper = LocalGripper()
    hardware = HardwareStation(arm, cameras, gripper, station_settings(station_config()))
    assert hardware.hold() is None
    return hardware, arm, gripper


class TestCartesianTracking(unittest.TestCase):
    def test_cartesian_action_tracks_the_delta_and_records_the_canonical_joint_action(self) -> None:
        hardware, arm, gripper = cartesian_station()
        try:
            before = arm.q.copy()
            self.assertIsNone(hardware.apply([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25], "cartesian_velocity"))
            self.assertEqual(hardware.last_warnings(), ())
            canonical = hardware.last_canonical_action()
            assert canonical is not None
            self.assertEqual(len(canonical), 8)
            self.assertAlmostEqual(canonical[7], 0.25)
            target = arm.targets[-1]
            np.testing.assert_allclose(target, before + droid.ACTION_SCALE * np.asarray(canonical[:7]), atol=1e-12)
            expected_dq0 = 0.5 * droid.MAX_LIN_DELTA / (1.0 + droid.REGULARIZATION_WEIGHT)
            self.assertAlmostEqual(float(canonical[0] * droid.ACTION_SCALE), expected_dq0, places=9)
            self.assertAlmostEqual(float(target[0]), float(before[0] + expected_dq0), places=9)
            self.assertAlmostEqual(gripper.position, 0.25)
            self.assertEqual(len(arm.jacobian_qs), 1)
            np.testing.assert_array_equal(arm.jacobian_qs[0], before)
            values = hardware.observe()
            self.assertEqual(values["observation/joint_target"], [float(v) for v in target])
        finally:
            hardware.close()

    def test_l2_normalization_is_applied_per_triple_before_scaling(self) -> None:
        hardware, _arm, _gripper = cartesian_station()
        try:
            self.assertIsNone(hardware.apply([3.0, 4.0, 0.0, 0.0, 2.0, 0.0, 0.0], "cartesian_velocity"))
            canonical = hardware.last_canonical_action()
            assert canonical is not None
            dq = np.asarray(canonical[:7]) * droid.ACTION_SCALE
            expected = np.array([0.6 * 0.075, 0.8 * 0.075, 0.0, 0.0, 0.15, 0.0]) / (1.0 + droid.REGULARIZATION_WEIGHT)
            np.testing.assert_allclose(dq[:6], expected, atol=1e-12)
            self.assertEqual(hardware.spec()["action_normalizations"], 1)
            self.assertIsNone(hardware.apply([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], "cartesian_velocity"))
            self.assertEqual(hardware.spec()["action_normalizations"], 1)
        finally:
            hardware.close()

    def test_cartesian_uses_the_measured_joint_state_and_jacobian(self) -> None:
        hardware, arm, _gripper = cartesian_station()
        try:
            self.assertIsNone(hardware.reset())
            self.assertIsNone(hardware.apply([0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "cartesian_velocity"))
            np.testing.assert_array_equal(arm.jacobian_qs[0], droid.RESET_JOINTS)
            np.testing.assert_allclose(
                arm.targets[-1], droid.RESET_JOINTS + 0.2 * np.asarray(hardware.last_canonical_action()[:7])
            )
        finally:
            hardware.close()

    def test_gripper_is_clipped_and_canonical_carries_the_clipped_value(self) -> None:
        hardware, _arm, gripper = cartesian_station()
        try:
            self.assertIsNone(hardware.apply([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5], "cartesian_velocity"))
            canonical = hardware.last_canonical_action()
            assert canonical is not None
            self.assertEqual(canonical[7], 1.0)
            self.assertEqual(gripper.position, 1.0)
            self.assertIsNone(hardware.apply([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5], "cartesian_velocity"))
            canonical = hardware.last_canonical_action()
            assert canonical is not None
            self.assertEqual(canonical[7], 0.0)
        finally:
            hardware.close()


class TestIkFailureIsAValue(unittest.TestCase):
    def test_an_ik_failure_holds_the_previous_target_and_warns(self) -> None:
        hardware, arm, gripper = cartesian_station()
        try:
            self.assertIsNone(hardware.apply([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3], "cartesian_velocity"))
            previous_target = arm.targets[-1].copy()
            previous_gripper = gripper.position
            targets_before = len(arm.targets)
            commands_before = len(gripper.commands)
            arm.q = droid.JOINT_LIMITS[:, 0].copy()  # outside the 0.3 rad margin
            arm._target = None
            outcome = hardware.apply([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9], "cartesian_velocity")
            self.assertIsNone(outcome)
            self.assertEqual(hardware.last_warnings(), ("ik_failure",))
            self.assertIsNone(hardware.last_canonical_action())
            self.assertEqual(len(arm.targets), targets_before)
            self.assertEqual(len(gripper.commands), commands_before)
            self.assertEqual(gripper.position, previous_gripper)
            values = hardware.observe()
            self.assertEqual(values["observation/joint_target"], [float(v) for v in previous_target])
        finally:
            hardware.close()

    def test_a_singular_or_malformed_jacobian_is_an_ik_failure_warning_not_a_crash(self) -> None:
        hardware, arm, _gripper = cartesian_station()
        try:
            for bad in (np.full((6, 7), np.nan), np.zeros((5, 7)), np.zeros((7, 6))):
                arm.jacobian_matrix = np.asarray(bad, dtype=np.float64)
                self.assertIsNone(hardware.apply([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "cartesian_velocity"))
                self.assertEqual(hardware.last_warnings(), ("ik_failure",))
                self.assertIsNone(hardware.last_canonical_action())
                self.assertEqual(arm.targets, [])
        finally:
            hardware.close()

    def test_the_warning_is_not_cumulative_and_clears_on_the_next_action(self) -> None:
        hardware, arm, _gripper = cartesian_station()
        try:
            arm.q = droid.JOINT_LIMITS[:, 0].copy()
            arm._target = None
            self.assertIsNone(hardware.apply([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "cartesian_velocity"))
            self.assertEqual(hardware.last_warnings(), ("ik_failure",))
            arm.q = droid.RESET_JOINTS.copy()
            arm._target = None
            self.assertIsNone(hardware.apply([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1], "cartesian_velocity"))
            self.assertEqual(hardware.last_warnings(), ())
            self.assertIsNotNone(hardware.last_canonical_action())
            self.assertIsNone(hardware.hold())
            self.assertEqual(hardware.last_warnings(), ())
            self.assertIsNone(hardware.last_canonical_action())
        finally:
            hardware.close()

    def test_a_jacobian_hardware_fault_is_returned_as_a_fault(self) -> None:
        hardware, arm, _gripper = cartesian_station()
        try:
            fault = HardwareFault("command", "no kinematic model")
            arm.jacobian_fault = fault
            outcome = hardware.apply([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "cartesian_velocity")
            self.assertIs(outcome, fault)
            self.assertEqual(arm.targets, [])
            self.assertEqual(hardware.last_warnings(), ())
            self.assertIsNone(hardware.last_canonical_action())
        finally:
            hardware.close()

    def test_a_joint_target_outside_the_limits_is_still_a_terminal_invalid_action(self) -> None:
        hardware, arm, _gripper = cartesian_station()
        try:
            arm.q[0] = droid.JOINT_LIMITS[0, 1] - 0.005
            outcome = hardware.apply([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "joint_velocity")
            self.assertIsInstance(outcome, str)
            self.assertIn("outside the DROID joint limits", outcome)
            self.assertEqual(arm.targets, [])
        finally:
            hardware.close()


class TestMalformedCartesianActions(unittest.TestCase):
    def test_malformed_cartesian_actions_are_terminal_invalid_action_strings(self) -> None:
        hardware, arm, _gripper = cartesian_station()
        try:
            bad_actions: list[object] = [
                [0.0] * 6,
                [0.0] * 8,
                [0.0] * 6 + [float("nan")],
                [0.0] * 6 + ["x"],
                {"linear": 1.0},
                "not-a-list",
            ]
            for action in bad_actions:
                outcome = hardware.apply(action, "cartesian_velocity")
                self.assertIsInstance(outcome, str)
                self.assertNotIsInstance(outcome, HardwareFault)
                self.assertIsNone(hardware.last_canonical_action())
                self.assertEqual(hardware.last_warnings(), ())
                self.assertEqual(arm.targets, [])
        finally:
            hardware.close()

    def test_an_unsupported_mode_is_a_terminal_invalid_action_string(self) -> None:
        hardware, arm, _gripper = cartesian_station()
        try:
            outcome = hardware.apply([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "velocity")
            self.assertIsInstance(outcome, str)
            assert isinstance(outcome, str)
            self.assertIn("unsupported action mode", outcome)
            self.assertEqual(arm.targets, [])
        finally:
            hardware.close()

    def test_a_null_action_is_a_hold_in_every_mode(self) -> None:
        hardware, arm, _gripper = cartesian_station()
        try:
            for index, mode in enumerate(("joint_velocity", "cartesian_velocity"), start=1):
                self.assertIsNone(hardware.apply(None, mode))
                self.assertIsNone(hardware.last_canonical_action())
                self.assertEqual(hardware.last_warnings(), ())
                self.assertEqual(len(arm.targets), index)  # the hold re-sends the held target
                self.assertTrue(np.allclose(arm.targets[-1], droid.RESET_JOINTS))
        finally:
            hardware.close()


class TestJointCanonicalAction(unittest.TestCase):
    def test_joint_velocity_canonical_is_the_normalized_action_plus_clipped_gripper(self) -> None:
        hardware, arm, gripper = cartesian_station()
        try:
            self.assertIsNone(hardware.apply([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -0.25, 0.4]))
            first = hardware.last_canonical_action()
            assert first is not None
            self.assertEqual(first, (0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -0.25, 0.4))
            self.assertEqual(hardware.last_warnings(), ())
            np.testing.assert_allclose(arm.targets[-1], arm.q + droid.ACTION_SCALE * np.asarray(first[:7]), atol=1e-12)
            self.assertIsNone(hardware.apply([2.0] * 7 + [2.0]))
            self.assertEqual(hardware.last_canonical_action(), (1.0,) * 8)
            np.testing.assert_allclose(arm.targets[-1], arm.q + droid.ACTION_SCALE * np.ones(7), atol=1e-12)
            self.assertAlmostEqual(gripper.position, 1.0)
            self.assertEqual(hardware.spec()["action_normalizations"], 1)
        finally:
            hardware.close()

    def test_canonical_is_none_before_any_action_and_after_reset(self) -> None:
        hardware, _arm, _gripper = cartesian_station()
        try:
            self.assertIsNone(hardware.last_canonical_action())
            self.assertEqual(hardware.last_warnings(), ())
            self.assertIsNone(hardware.apply([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
            self.assertIsNotNone(hardware.last_canonical_action())
            self.assertIsNone(hardware.reset())
            self.assertIsNone(hardware.last_canonical_action())
        finally:
            hardware.close()


if __name__ == "__main__":
    unittest.main()
