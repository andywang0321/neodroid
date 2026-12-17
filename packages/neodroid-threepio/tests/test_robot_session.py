"""Session lifecycle: hello/welcome, spec, warnings, close (contract §3, §4, §9)."""

from __future__ import annotations

import unittest

import threepio
from neodroid_protocol.codec import dumps
from neodroid_protocol.types import Manifest
from threepio.robot import Robot

from . import support


def make_robot(transport: support.ScriptedTransport, **options: object) -> Robot:
    return support.make_robot(transport, **options)


class TestHandshake(unittest.TestCase):
    def test_hello_is_the_first_message_and_carries_the_request(self) -> None:
        transport = support.ScriptedTransport([support.welcome_message()])
        robot = make_robot(transport, image_size=(8, 6))
        hello = transport.sent_messages[0]
        self.assertEqual(hello["type"], "hello")
        self.assertEqual(hello["api_version"], "2.0")
        self.assertEqual(hello["client"], {"name": "threepio", "version": threepio.__version__})
        self.assertEqual(hello["rate_hz"], 15.0)
        self.assertEqual(hello["config"], {"image_width": 8, "image_height": 6})
        self.assertNotIn("action_mode", hello)
        robot.close()

    def test_default_image_config_is_the_droid_resolution(self) -> None:
        transport = support.ScriptedTransport([support.welcome_message()])
        robot = make_robot(transport)
        self.assertEqual(transport.sent_messages[0]["config"], {"image_width": 320, "image_height": 180})
        robot.close()

    def test_manifest_and_control_rate_come_from_the_welcome(self) -> None:
        transport = support.ScriptedTransport([support.welcome_message()])
        robot = make_robot(transport)
        self.assertIsInstance(robot.manifest, Manifest)
        self.assertEqual(robot.manifest.station, "mock")
        self.assertEqual(robot.manifest.action_modes["joint_velocity"].shape, (8,))
        self.assertEqual(robot.manifest.recording.datasets_port, 9091)
        self.assertEqual(robot.control_rate, 15.0)
        robot.close()

    def test_context_manager_sends_close_and_closes_the_transport(self) -> None:
        transport = support.ScriptedTransport([support.welcome_message()])
        with make_robot(transport) as robot:
            self.assertIsInstance(robot, Robot)
            self.assertFalse(transport.closed)
        self.assertTrue(transport.closed)
        self.assertEqual(transport.sent_messages[-1], {"type": "close"})
        self.assertEqual(transport.close_calls, 1)

    def test_close_is_idempotent(self) -> None:
        transport = support.ScriptedTransport([support.welcome_message()])
        robot = make_robot(transport)
        robot.close()
        robot.close()
        self.assertEqual(transport.close_calls, 1)
        self.assertEqual([message["type"] for message in transport.sent_messages], ["hello", "close"])


class TestHandshakeFailure(unittest.TestCase):
    def test_session_busy_raises_and_closes(self) -> None:
        transport = support.ScriptedTransport([support.error_message("session_busy")])
        with self.assertRaises(threepio.SessionBusy):
            make_robot(transport)
        self.assertTrue(transport.closed)

    def test_api_version_error_raises_protocol_error(self) -> None:
        transport = support.ScriptedTransport([support.error_message("api_version")])
        with self.assertRaises(threepio.ProtocolError):
            make_robot(transport)
        self.assertTrue(transport.closed)

    def test_unexpected_message_while_waiting_for_welcome(self) -> None:
        transport = support.ScriptedTransport([support.observation_message(0, tick=0)])
        with self.assertRaises(threepio.ProtocolError):
            make_robot(transport)

    def test_closed_message_while_waiting_for_welcome(self) -> None:
        transport = support.ScriptedTransport([dumps({"type": "closed"})])
        with self.assertRaises(threepio.Disconnected):
            make_robot(transport)

    def test_exhausted_connection_while_waiting_for_welcome(self) -> None:
        transport = support.ScriptedTransport([])
        with self.assertRaises(threepio.Disconnected):
            make_robot(transport)


class TestSpec(unittest.TestCase):
    def test_spec_returns_the_response_data(self) -> None:
        transport = support.ScriptedTransport([support.welcome_message(), support.spec_response_message(0)])
        with make_robot(transport) as robot:
            data = robot.spec()
        self.assertEqual(transport.sent_messages[1], {"type": "spec", "seq": 0})
        self.assertEqual(data["achieved_rate_hz"], 14.97)
        self.assertEqual(data["tick_jitter_ms"], 1.4)

    def test_spec_sequence_continues_after_reset(self) -> None:
        script = [support.welcome_message(), *support.observation_script(0, tick=0)]
        script.append(support.spec_response_message(1))
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot:
            robot.reset()
            robot.spec()
        self.assertEqual(transport.sent_messages[2], {"type": "spec", "seq": 1})

    def test_spec_rejects_a_mismatched_request_seq(self) -> None:
        transport = support.ScriptedTransport([support.welcome_message(), support.spec_response_message(7)])
        with make_robot(transport) as robot, self.assertRaises(threepio.ProtocolError):
            robot.spec()

    def test_spec_rejects_a_missing_finite_rate(self) -> None:
        response = support.spec_response_message(0, tick_jitter_ms=None)
        transport = support.ScriptedTransport([support.welcome_message(), response])
        with make_robot(transport) as robot, self.assertRaises(threepio.ProtocolError):
            robot.spec()


class TestWarnings(unittest.TestCase):
    def test_status_warnings_accumulate_and_drain(self) -> None:
        script = [support.welcome_message(), support.status_message(), *support.observation_script(0, tick=0)]
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot:
            robot.reset()
            self.assertEqual(robot.last_warnings, ["late_action"])
            self.assertEqual(robot.last_warnings, [])

    def test_info_status_is_not_a_warning(self) -> None:
        script = [support.welcome_message(), support.status_message(level="info", code="ok")]
        script += support.observation_script(0, tick=0)
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot:
            robot.reset()
            self.assertEqual(robot.last_warnings, [])

    def test_observation_warnings_are_reported(self) -> None:
        script = [support.welcome_message(), *support.observation_script(0, tick=0, warnings=["late_action"])]
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot:
            robot.reset()
            self.assertEqual(robot.last_warnings, ["late_action"])


if __name__ == "__main__":
    unittest.main()
