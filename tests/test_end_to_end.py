"""End-to-end acceptance: the mock station and the client over a real socket.

This is the M0 acceptance test. It is skipped while the packages are still
being implemented; after W2 and W3 merge it must run. It deliberately uses
only the public surfaces: the ``artoo-mock`` module entry point and
``threepio.Robot``.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import unittest
from typing import Any

try:
    import artoo  # noqa: F401
    import threepio

    Robot: Any = getattr(threepio, "Robot", None)
    SessionBusy: Any = getattr(threepio, "SessionBusy", None)
    HAS_PACKAGES = Robot is not None
except ImportError:  # pragma: no cover - only while M0 is in flight
    Robot = None
    SessionBusy = None
    HAS_PACKAGES = False


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_port(port: int, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)
    raise AssertionError(f"mock station did not open port {port} within {timeout_s} s")


@unittest.skipUnless(HAS_PACKAGES, "artoo/threepio not implemented yet")
class TestEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.port = free_port()
        self.process = subprocess.Popen(
            [sys.executable, "-m", "artoo.mock", "--host", "127.0.0.1", "--port", str(self.port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        wait_for_port(self.port)

    def tearDown(self) -> None:
        self.process.terminate()
        try:
            self.process.communicate(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover
            self.process.kill()
            self.process.communicate()

    def test_reset_and_twenty_steps(self) -> None:
        with Robot(host="127.0.0.1", port=self.port, rate=15.0) as robot:
            obs = robot.reset()
            self.assertEqual(obs["neodroid/tick"], 0)
            self.assertIn("observation/joint_position", obs)
            self.assertEqual(obs["observation/joint_position"].shape, (7,))
            ticks = [obs["neodroid/tick"]]
            for _ in range(20):
                obs = robot.step([0.0] * 8)
                ticks.append(obs["neodroid/tick"])
            self.assertEqual(ticks, list(range(21)))
            spec = robot.spec()
            self.assertGreater(spec["achieved_rate_hz"], 0.0)
            self.assertTrue(spec["tick_jitter_ms"] >= 0.0)

    def test_reset_restarts_the_tick_counter(self) -> None:
        with Robot(host="127.0.0.1", port=self.port, rate=15.0) as robot:
            robot.reset()
            for _ in range(3):
                robot.step([0.0] * 8)
            obs = robot.reset()
            self.assertEqual(obs["neodroid/tick"], 0)

    def test_second_client_is_rejected(self) -> None:
        with Robot(host="127.0.0.1", port=self.port, rate=15.0), self.assertRaises(SessionBusy):
            Robot(host="127.0.0.1", port=self.port, rate=15.0)


if __name__ == "__main__":
    unittest.main()
