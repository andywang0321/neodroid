"""Deterministic mock arm (contract §6) and synthetic cameras."""

from __future__ import annotations

import math
import unittest

import numpy as np
from artoo.sim import (
    JOINT_LIMITS,
    PLANT_GAIN,
    RESET_POSE,
    VELOCITY_SCALE,
    MockArm,
    SyntheticCameras,
    parse_action,
)

ZERO_VELOCITY = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _arm() -> MockArm:
    arm = MockArm()
    arm.reset()
    return arm


def _one_hot(velocity: float) -> list[float]:
    return [velocity, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


class TestResetPose(unittest.TestCase):
    def test_reset_pose_is_droid_reset_q(self) -> None:
        expected = (0.0, -math.pi / 5, 0.0, -4 * math.pi / 5, 0.0, 3 * math.pi / 5, 0.0)
        self.assertEqual(tuple(_arm().q), expected)

    def test_reset_restores_pose_target_and_gripper(self) -> None:
        arm = _arm()
        arm.apply([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0])
        arm.reset()
        self.assertEqual(tuple(arm.q), RESET_POSE)
        self.assertEqual(tuple(arm.target), RESET_POSE)
        self.assertEqual(arm.gripper, 0.0)
        self.assertEqual(arm.normalizations, 0)


class TestApply(unittest.TestCase):
    def test_zero_velocity_does_not_move_the_arm(self) -> None:
        arm = _arm()
        arm.apply(ZERO_VELOCITY)
        self.assertEqual(tuple(arm.q), RESET_POSE)
        self.assertEqual(arm.normalizations, 0)

    def test_velocity_uses_the_plant_gain(self) -> None:
        arm = _arm()
        arm.apply(_one_hot(0.5))
        q_target = RESET_POSE[0] + VELOCITY_SCALE * 0.5
        expected = RESET_POSE[0] + PLANT_GAIN * (q_target - RESET_POSE[0])
        self.assertAlmostEqual(arm.q[0], expected)
        self.assertAlmostEqual(arm.target[0], q_target)

    def test_large_velocity_is_normalized_and_counted(self) -> None:
        arm = _arm()
        arm.apply([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(arm.normalizations, 1)
        q_target = RESET_POSE[0] + VELOCITY_SCALE
        self.assertAlmostEqual(arm.target[0], q_target)

    def test_normalization_divides_by_max_abs(self) -> None:
        arm = _arm()
        arm.apply([2.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(arm.target[0], RESET_POSE[0] + VELOCITY_SCALE * 0.5)
        self.assertAlmostEqual(arm.target[1], RESET_POSE[1] + VELOCITY_SCALE * -1.0)

    def test_normalizations_accumulate_until_reset(self) -> None:
        arm = _arm()
        arm.apply([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        arm.apply([0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(arm.normalizations, 2)

    def test_gripper_is_clipped_to_unit_interval(self) -> None:
        arm = _arm()
        arm.apply([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5])
        self.assertEqual(arm.gripper, 1.0)
        arm.apply([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5])
        self.assertEqual(arm.gripper, 0.0)

    def test_joint_targets_stay_within_limits(self) -> None:
        arm = _arm()
        for _ in range(200):
            arm.apply([1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
        for position, (low, high) in zip(arm.q, JOINT_LIMITS):
            self.assertGreaterEqual(position, low)
            self.assertLessEqual(position, high)
        for position, (low, high) in zip(arm.target, JOINT_LIMITS):
            self.assertGreaterEqual(position, low)
            self.assertLessEqual(position, high)


class TestHold(unittest.TestCase):
    def test_hold_relaxes_toward_the_previous_target(self) -> None:
        arm = _arm()
        arm.apply(_one_hot(0.5))
        after_apply = arm.q[0]
        target = arm.target[0]
        arm.step_toward_target()
        expected = after_apply + PLANT_GAIN * (target - after_apply)
        self.assertAlmostEqual(arm.q[0], expected)

    def test_hold_converges_to_the_target(self) -> None:
        arm = _arm()
        arm.apply(_one_hot(0.5))
        target = arm.target[0]
        for _ in range(100):
            arm.step_toward_target()
        self.assertAlmostEqual(arm.q[0], target, places=6)


class TestObserve(unittest.TestCase):
    def test_observation_keys_and_shapes(self) -> None:
        values = _arm().observe()
        self.assertEqual(
            list(values),
            [
                "observation/joint_position",
                "observation/joint_velocity",
                "observation/gripper_position",
                "observation/joint_target",
            ],
        )
        self.assertEqual(len(values["observation/joint_position"]), 7)
        self.assertEqual(len(values["observation/joint_velocity"]), 7)
        self.assertEqual(len(values["observation/gripper_position"]), 1)
        self.assertEqual(len(values["observation/joint_target"]), 7)

    def test_joint_position_observation_is_q(self) -> None:
        arm = _arm()
        arm.apply(_one_hot(0.5))
        self.assertEqual(tuple(arm.observe()["observation/joint_position"]), tuple(arm.q))

    def test_joint_target_observation_is_the_measured_q(self) -> None:
        arm = _arm()
        arm.apply(_one_hot(0.5))
        self.assertEqual(tuple(arm.observe()["observation/joint_target"]), tuple(arm.q))


class TestParseAction(unittest.TestCase):
    def test_null_is_hold(self) -> None:
        self.assertEqual(parse_action(None), (None, None))

    def test_valid_action_parses_to_floats(self) -> None:
        action, problem = parse_action([1, 0, 0, 0, 0, 0, 0, 0])
        self.assertIsNone(problem)
        self.assertEqual(action, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_wrong_length_is_a_problem(self) -> None:
        action, problem = parse_action([0.0] * 7)
        self.assertIsNone(action)
        self.assertIsNotNone(problem)

    def test_wrong_length_above_eight_is_a_problem(self) -> None:
        _, problem = parse_action([0.0] * 9)
        self.assertIsNotNone(problem)

    def test_non_finite_is_a_problem(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                action, problem = parse_action([bad, 0, 0, 0, 0, 0, 0, 0])
                self.assertIsNone(action)
                self.assertIsNotNone(problem)

    def test_non_numeric_is_a_problem(self) -> None:
        action, problem = parse_action([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "open"])
        self.assertIsNone(action)
        self.assertIsNotNone(problem)

    def test_boolean_element_is_a_problem(self) -> None:
        _, problem = parse_action([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True])
        self.assertIsNotNone(problem)

    def test_non_sequence_is_a_problem(self) -> None:
        _, problem = parse_action("action")
        self.assertIsNotNone(problem)


class TestCameras(unittest.TestCase):
    def test_renders_both_camera_keys(self) -> None:
        images = SyntheticCameras(320, 180).render(0)
        self.assertEqual(
            list(images),
            ["observation/wrist_image_left", "observation/exterior_image_1_left"],
        )

    def test_images_are_uint8_rgb_arrays(self) -> None:
        for image in SyntheticCameras(320, 180).render(3).values():
            self.assertIsInstance(image, np.ndarray)
            self.assertEqual(image.shape, (180, 320, 3))
            self.assertEqual(image.dtype, np.uint8)

    def test_rendering_is_deterministic(self) -> None:
        cameras = SyntheticCameras(320, 180)
        for key in cameras.render(0):
            self.assertEqual(cameras.render(5)[key].tobytes(), cameras.render(5)[key].tobytes())

    def test_images_move_with_the_tick(self) -> None:
        cameras = SyntheticCameras(320, 180)
        for key in cameras.render(0):
            self.assertNotEqual(cameras.render(0)[key].tobytes(), cameras.render(1)[key].tobytes())

    def test_respects_configured_size(self) -> None:
        for image in SyntheticCameras(64, 48).render(2).values():
            self.assertEqual(image.shape, (48, 64, 3))


if __name__ == "__main__":
    unittest.main()
