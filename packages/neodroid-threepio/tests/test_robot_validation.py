"""Rejection paths: invalid actions, malformed observations, wire errors (contract §8, §11)."""

from __future__ import annotations

import unittest
from typing import Any

import threepio
from neodroid_protocol.codec import dumps
from threepio.robot import Robot

from . import support


def make_robot(transport: support.ScriptedTransport, **options: object) -> Robot:
    return support.make_robot(transport, **options)


def ready_script() -> list[str | bytes]:
    return [support.welcome_message(), *support.observation_script(0, tick=0)]


def joint_only_manifest() -> dict[str, Any]:
    data = support.manifest_dict()
    del data["action_modes"]["cartesian_velocity"]
    return data


class TestActionRejectionBeforeSend(unittest.TestCase):
    def assert_not_sent(self, action: object, action_mode: str = "joint_velocity") -> None:
        transport = support.ScriptedTransport(ready_script())
        with make_robot(transport) as robot:
            robot.reset()
            sent_after_reset = len(transport.sent)
            with self.assertRaises(threepio.ProtocolError):
                robot.step(action, action_mode=action_mode)
            self.assertEqual(len(transport.sent), sent_after_reset)

    def test_wrong_length(self) -> None:
        self.assert_not_sent([0.0] * 7)
        self.assert_not_sent([0.0] * 9)
        self.assert_not_sent([0.0] * 8, "cartesian_velocity")
        self.assert_not_sent([0.0] * 6, "cartesian_velocity")

    def test_non_finite(self) -> None:
        self.assert_not_sent([0.0] * 7 + [float("nan")])
        self.assert_not_sent([0.0] * 7 + [float("inf")])
        self.assert_not_sent([0.0] * 6 + [float("nan")], "cartesian_velocity")

    def test_unknown_dict_key(self) -> None:
        self.assert_not_sent({"arm.joint_velocity": [0.0] * 7, "gripper.position": 0.0, "extra": 1})
        self.assert_not_sent({"arm.cartesian_velocity": [0.0] * 6, "gripper.position": 0.0, "extra": 1})

    def test_dict_with_both_arm_keys_is_rejected(self) -> None:
        action = {
            "arm.joint_velocity": [0.0] * 7,
            "arm.cartesian_velocity": [0.0] * 6,
            "gripper.position": 0.0,
        }
        self.assert_not_sent(action)

    def test_dict_without_an_arm_key_is_rejected(self) -> None:
        self.assert_not_sent({"gripper.position": 0.0})

    def test_dict_arm_vector_must_match_its_mode(self) -> None:
        self.assert_not_sent({"arm.cartesian_velocity": [0.0] * 7, "gripper.position": 0.0})

    def test_dict_mode_must_not_conflict_with_the_explicit_mode(self) -> None:
        action = {"arm.joint_velocity": [0.0] * 7, "gripper.position": 0.0}
        self.assert_not_sent(action, "cartesian_velocity")

    def test_not_an_action(self) -> None:
        self.assert_not_sent("hold")

    def test_non_string_mode_is_rejected(self) -> None:
        self.assert_not_sent([0.0] * 8, 3)  # type: ignore[arg-type]

    def test_unadvertised_mode_is_rejected_before_send(self) -> None:
        for mode in ("cartesian_velocity", "teleport"):
            with self.subTest(mode=mode):
                script = [support.welcome_message(joint_only_manifest()), *support.observation_script(0, tick=0)]
                transport = support.ScriptedTransport(script)
                with make_robot(transport) as robot:
                    robot.reset()
                    sent_after_reset = len(transport.sent)
                    with self.assertRaises(threepio.ProtocolError):
                        robot.step([0.1] * 7, action_mode=mode)
                    self.assertEqual(len(transport.sent), sent_after_reset)


class TestObservationRejection(unittest.TestCase):
    def assert_observation_rejected(self, observation: str, frames: list[bytes] | None = None) -> None:
        script = [support.welcome_message(), observation]
        script += support.frames_for(0, support.default_images()) if frames is None else frames
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot, self.assertRaises(threepio.ProtocolError):
            robot.reset()

    def test_wrong_value_shape(self) -> None:
        values = support.default_values()
        values["observation/joint_position"] = [0.0] * 6
        self.assert_observation_rejected(support.observation_message(0, tick=0, values=values))

    def test_missing_observation_value(self) -> None:
        values = support.default_values()
        del values["observation/joint_velocity"]
        self.assert_observation_rejected(support.observation_message(0, tick=0, values=values))

    def test_unknown_observation_value(self) -> None:
        values = support.default_values()
        values["observation/extra"] = [0.0]
        self.assert_observation_rejected(support.observation_message(0, tick=0, values=values))

    def test_non_finite_observation_value(self) -> None:
        text = support.observation_message(0, tick=0).replace("0.0, -0.628", "NaN, -0.628")
        self.assert_observation_rejected(text)

    def test_mismatched_request_seq(self) -> None:
        self.assert_observation_rejected(support.observation_message(5, tick=0))

    def test_malformed_prev_action(self) -> None:
        self.assert_observation_rejected(support.observation_message(0, tick=1, prev_action={"seq": "x"}))

    def test_unknown_image_key(self) -> None:
        images = [support.image_entry("observation/unknown_image")]
        frames = [support.image_frame("observation/unknown_image", 0)]
        self.assert_observation_rejected(support.observation_message(0, tick=0, images=images), frames)

    def test_image_frame_with_bad_key(self) -> None:
        frames = [support.image_frame("observation/exterior_image_1_left", 0)]
        frames.append(support.image_frame("observation/wrist_image_left", 0))
        self.assert_observation_rejected(support.observation_message(0, tick=0), frames)

    def test_image_frame_with_bad_payload(self) -> None:
        frames = [support.image_frame("observation/wrist_image_left", 0)[:-1]]
        frames += support.frames_for(0, support.default_images())[1:]
        self.assert_observation_rejected(support.observation_message(0, tick=0), frames)

    def test_image_declared_size_mismatches_the_frame(self) -> None:
        images = support.default_images()
        images[0]["bytes"] = 1
        self.assert_observation_rejected(support.observation_message(0, tick=0, images=images))

    def test_text_where_a_frame_is_expected(self) -> None:
        script = [support.welcome_message(), support.observation_message(0, tick=0), "surprise"]
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot, self.assertRaises(threepio.ProtocolError):
            robot.reset()

    def test_frame_where_text_is_expected(self) -> None:
        script = [support.welcome_message(), support.image_frame("observation/wrist_image_left", 0)]
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot, self.assertRaises(threepio.ProtocolError):
            robot.reset()

    def test_invalid_json(self) -> None:
        script = [support.welcome_message(), "{not json"]
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot, self.assertRaises(threepio.ProtocolError):
            robot.reset()

    def test_empty_message_means_the_connection_closed(self) -> None:
        script = [support.welcome_message(), ""]
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot, self.assertRaises(threepio.Disconnected):
            robot.reset()

    def test_empty_frame_means_the_connection_closed(self) -> None:
        script = [support.welcome_message(), support.observation_message(0, tick=0), ""]
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot, self.assertRaises(threepio.Disconnected):
            robot.reset()

    def test_closed_message_during_reset(self) -> None:
        script = [support.welcome_message(), dumps({"type": "closed"})]
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot, self.assertRaises(threepio.Disconnected):
            robot.reset()


class TestWireErrorMapping(unittest.TestCase):
    def assert_wire_error(self, code: str) -> Exception:
        transport = support.ScriptedTransport([support.welcome_message(), support.error_message(code)])
        with make_robot(transport) as robot, self.assertRaises(threepio.ThreepioError) as caught:
            robot.reset()
        return caught.exception

    def test_station_error_codes(self) -> None:
        for code in ("internal", "closed", "unexpected_code"):
            error = self.assert_wire_error(code)
            self.assertIsInstance(error, threepio.StationError, code)
            self.assertEqual(error.code, code)  # type: ignore[attr-defined]

    def test_action_timeout(self) -> None:
        self.assertIsInstance(self.assert_wire_error("action_timeout"), threepio.ActionTimeout)

    def test_protocol_errors(self) -> None:
        for code in ("protocol", "invalid_action", "unsupported_mode"):
            self.assertIsInstance(self.assert_wire_error(code), threepio.ProtocolError, code)

    def test_session_busy_after_connect(self) -> None:
        self.assertIsInstance(self.assert_wire_error("session_busy"), threepio.SessionBusy)


if __name__ == "__main__":
    unittest.main()
