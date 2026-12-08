"""Client readiness: the first reset may wait for a cold station to warm."""

from __future__ import annotations

import unittest

import threepio
from neodroid_protocol.codec import dumps

from . import support


def make_robot(transport: support.ScriptedTransport, **options: object) -> threepio.Robot:
    return support.make_robot(transport, **options)


class TestReadinessTimeout(unittest.TestCase):
    def test_reset_uses_the_readiness_timeout(self) -> None:
        transport = support.ScriptedTransport([support.welcome_message(), *support.observation_script(0, tick=0)])
        with make_robot(transport, readiness_timeout=12.0) as robot:
            robot.reset()
        self.assertIn(12.0, transport.recv_timeouts)

    def test_default_readiness_timeout_is_longer_than_a_socket_timeout(self) -> None:
        transport = support.ScriptedTransport([support.welcome_message(), *support.observation_script(0, tick=0)])
        with make_robot(transport) as robot:
            robot.reset()
        self.assertIn(30.0, transport.recv_timeouts)

    def test_invalid_readiness_timeout_is_rejected(self) -> None:
        for value in (0.0, -1.0, float("nan"), True):
            with self.subTest(value=value), self.assertRaises(threepio.ProtocolError):
                make_robot(support.ScriptedTransport([]), readiness_timeout=value)


class TestWaitReady(unittest.TestCase):
    def test_polls_the_lifecycle_state_and_returns_ready(self) -> None:
        script = [
            support.welcome_message(),
            support.spec_response_message(0, lifecycle={"state": "warming"}),
            support.spec_response_message(1, lifecycle={"state": "ready"}),
        ]
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot:
            self.assertEqual(robot.wait_ready(timeout_s=1.0), "ready")
        self.assertEqual(transport.sent_messages[1]["type"], "spec")
        self.assertEqual(transport.sent_messages[2]["type"], "spec")

    def test_old_station_without_lifecycle_is_ready(self) -> None:
        transport = support.ScriptedTransport([support.welcome_message(), support.spec_response_message(0)])
        with make_robot(transport) as robot:
            self.assertEqual(robot.wait_ready(timeout_s=1.0), "ready")

    def test_fault_is_not_readiness(self) -> None:
        response = support.spec_response_message(
            0,
            lifecycle={"state": "fault", "last_error": "arm offline"},
        )
        transport = support.ScriptedTransport([support.welcome_message(), response])
        with make_robot(transport) as robot, self.assertRaises(threepio.StationError) as raised:
            robot.wait_ready(timeout_s=1.0)
        self.assertEqual(raised.exception.code, "hardware_fault")
        self.assertTrue(raised.exception.recoverable)
        self.assertIn("arm offline", str(raised.exception))


class TestHardwareFaultCode(unittest.TestCase):
    def test_hardware_fault_is_a_recoverable_station_error(self) -> None:
        message = dumps({"type": "error", "code": "hardware_fault", "message": "arm offline", "recoverable": True})
        transport = support.ScriptedTransport([support.welcome_message(), message])
        with make_robot(transport) as robot, self.assertRaises(threepio.StationError) as raised:
            robot.reset()
        self.assertEqual(raised.exception.code, "hardware_fault")
        self.assertTrue(raised.exception.recoverable)


if __name__ == "__main__":
    unittest.main()
