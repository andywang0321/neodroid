"""The π0.5-DROID observation and action adapters (design §4b, m0 §W3)."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
import threepio
from threepio.droid import (
    ACTION_SIZE,
    CARTESIAN_SIZE,
    CARTESIAN_VELOCITY_KEY,
    CARTESIAN_VELOCITY_MODE,
    DEFAULT_ACTION_MODE,
    GRIPPER_KEY,
    JOINT_VELOCITY_KEY,
    JOINT_VELOCITY_MODE,
    OPENPI_OBSERVATION_KEYS,
    action_from,
    action_vector,
    to_action_dict,
    to_openpi,
)

from . import support


def observation() -> dict[str, Any]:
    return {
        "observation/exterior_image_1_left": np.zeros((4, 4, 3), dtype=np.uint8),
        "observation/wrist_image_left": np.ones((4, 4, 3), dtype=np.uint8),
        "observation/joint_position": support.joint_position_array(),
        "observation/gripper_position": np.zeros((1,), dtype=np.float32),
        "neodroid/tick": 3,
    }


class TestToOpenpi(unittest.TestCase):
    def test_maps_the_droid_request_keys_and_drops_diagnostics(self) -> None:
        obs = observation()
        request = to_openpi(obs, "pick up the cube")
        self.assertEqual(set(request), set(OPENPI_OBSERVATION_KEYS) | {"prompt"})
        self.assertEqual(request["prompt"], "pick up the cube")
        self.assertNotIn("neodroid/tick", request)
        for key in OPENPI_OBSERVATION_KEYS:
            self.assertIs(request[key], obs[key])

    def test_missing_observation_key_is_a_protocol_error(self) -> None:
        obs = observation()
        del obs["observation/wrist_image_left"]
        with self.assertRaises(threepio.ProtocolError):
            to_openpi(obs, "prompt")

    def test_prompt_must_be_a_string(self) -> None:
        with self.assertRaises(threepio.ProtocolError):
            to_openpi(observation(), 42)  # type: ignore[arg-type]


class TestActionFrom(unittest.TestCase):
    def test_accepts_a_plain_list(self) -> None:
        action = action_from([0.1] * ACTION_SIZE)
        self.assertEqual(action.shape, (ACTION_SIZE,))
        self.assertEqual(action[0], 0.1)

    def test_accepts_a_numpy_vector(self) -> None:
        action = action_from(np.arange(ACTION_SIZE, dtype=np.float32))
        self.assertEqual(action.shape, (ACTION_SIZE,))
        self.assertEqual(action.tolist(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])

    def test_accepts_the_named_dict(self) -> None:
        action = action_from({JOINT_VELOCITY_KEY: [0.0] * 7, GRIPPER_KEY: 0.5})
        self.assertEqual(action.shape, (ACTION_SIZE,))
        self.assertEqual(action[-1], 0.5)

    def test_to_action_dict_round_trips(self) -> None:
        source = np.arange(ACTION_SIZE, dtype=np.float64) / 8.0
        action = action_from(to_action_dict(source))
        np.testing.assert_allclose(action, source)


class TestActionRejection(unittest.TestCase):
    def assert_rejected(self, value: object) -> None:
        with self.assertRaises(threepio.ProtocolError):
            action_from(value)

    def test_wrong_length(self) -> None:
        self.assert_rejected([0.0] * 7)
        self.assert_rejected([0.0] * 9)
        self.assert_rejected(np.zeros((2, 4)))
        self.assert_rejected({JOINT_VELOCITY_KEY: [0.0] * 6, GRIPPER_KEY: 0.0})

    def test_non_finite_values(self) -> None:
        self.assert_rejected([0.0] * 7 + [float("nan")])
        self.assert_rejected([float("inf")] * ACTION_SIZE)
        self.assert_rejected({JOINT_VELOCITY_KEY: [0.0] * 7, GRIPPER_KEY: float("nan")})

    def test_wrong_type(self) -> None:
        self.assert_rejected("not an action")
        self.assert_rejected(None)
        self.assert_rejected([0.0] * 7 + ["0.0"])

    def test_unknown_or_missing_dict_keys(self) -> None:
        self.assert_rejected({JOINT_VELOCITY_KEY: [0.0] * 7, GRIPPER_KEY: 0.0, "extra": 1})
        self.assert_rejected({JOINT_VELOCITY_KEY: [0.0] * 7})
        self.assert_rejected({GRIPPER_KEY: 0.0})


class TestActionModes(unittest.TestCase):
    def test_mode_constants_name_the_wire_modes(self) -> None:
        self.assertEqual(DEFAULT_ACTION_MODE, JOINT_VELOCITY_MODE)
        self.assertEqual(JOINT_VELOCITY_MODE, "joint_velocity")
        self.assertEqual(CARTESIAN_VELOCITY_MODE, "cartesian_velocity")
        self.assertEqual(CARTESIAN_VELOCITY_KEY, "arm.cartesian_velocity")

    def test_cartesian_vector_needs_the_cartesian_mode(self) -> None:
        action = action_from([0.1] * CARTESIAN_SIZE, CARTESIAN_VELOCITY_MODE)
        self.assertEqual(action.shape, (CARTESIAN_SIZE,))
        self.assertEqual(action[0], 0.1)

    def test_joint_vector_with_the_cartesian_mode_is_rejected(self) -> None:
        with self.assertRaises(threepio.ProtocolError):
            action_from([0.1] * ACTION_SIZE, CARTESIAN_VELOCITY_MODE)

    def test_cartesian_dict_selects_its_own_mode(self) -> None:
        action = action_from({CARTESIAN_VELOCITY_KEY: [0.2] * 6, GRIPPER_KEY: 0.3})
        self.assertEqual(action.shape, (CARTESIAN_SIZE,))
        self.assertEqual(action.tolist(), [0.2] * 6 + [0.3])

    def test_joint_dict_with_an_explicit_cartesian_mode_conflicts(self) -> None:
        with self.assertRaises(threepio.ProtocolError):
            action_from({JOINT_VELOCITY_KEY: [0.0] * 7, GRIPPER_KEY: 0.0}, CARTESIAN_VELOCITY_MODE)

    def test_cartesian_dict_with_a_joint_sized_arm_is_rejected(self) -> None:
        with self.assertRaises(threepio.ProtocolError):
            action_from({CARTESIAN_VELOCITY_KEY: [0.0] * 7, GRIPPER_KEY: 0.0})

    def test_dict_with_both_arm_keys_is_rejected(self) -> None:
        action = {
            JOINT_VELOCITY_KEY: [0.0] * 7,
            CARTESIAN_VELOCITY_KEY: [0.0] * 6,
            GRIPPER_KEY: 0.0,
        }
        with self.assertRaises(threepio.ProtocolError):
            action_from(action)

    def test_unknown_mode_is_rejected(self) -> None:
        with self.assertRaises(threepio.ProtocolError):
            action_from([0.0] * ACTION_SIZE, "teleport")

    def test_to_action_dict_round_trips_in_cartesian_mode(self) -> None:
        source = np.arange(CARTESIAN_SIZE, dtype=np.float64) / 8.0
        named = to_action_dict(source, CARTESIAN_VELOCITY_MODE)
        self.assertEqual(set(named), {CARTESIAN_VELOCITY_KEY, GRIPPER_KEY})
        self.assertEqual(len(named[CARTESIAN_VELOCITY_KEY]), 6)
        np.testing.assert_allclose(action_from(named), source)

    def test_to_action_dict_infers_a_cartesian_dict(self) -> None:
        source = {CARTESIAN_VELOCITY_KEY: (0.5,) * 6, GRIPPER_KEY: 0.25}
        named = to_action_dict(source)
        self.assertEqual(set(named), {CARTESIAN_VELOCITY_KEY, GRIPPER_KEY})
        self.assertEqual(named[GRIPPER_KEY], 0.25)

    def test_action_vector_validates_the_size(self) -> None:
        self.assertEqual(action_vector([1.0, 2.0, 3.0], 3).tolist(), [1.0, 2.0, 3.0])
        with self.assertRaises(threepio.ProtocolError):
            action_vector([1.0, 2.0], 3)


if __name__ == "__main__":
    unittest.main()
