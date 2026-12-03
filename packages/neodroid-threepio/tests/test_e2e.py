"""End-to-end acceptance against the mock station (contract §11).

The test skips unless ``artoo.mock`` is importable, so the client suite stays
green while W2 is still in flight.
"""

from __future__ import annotations

import importlib.util
import socket
import subprocess
import sys
import time
import unittest

import threepio


def mock_available() -> bool:
    try:
        return importlib.util.find_spec("artoo.mock") is not None
    except ModuleNotFoundError:
        return False


HAS_MOCK = mock_available()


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


@unittest.skipUnless(HAS_MOCK, "artoo.mock is not installed on this branch")
class TestMockStation(unittest.TestCase):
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
        with threepio.Robot(host="127.0.0.1", port=self.port, rate=15.0) as robot:
            obs = robot.reset()
            self.assertEqual(obs["neodroid/tick"], 0)
            self.assertEqual(obs["observation/joint_position"].shape, (7,))
            ticks = [obs["neodroid/tick"]]
            for _ in range(20):
                ticks.append(robot.step([0.0] * 8)["neodroid/tick"])
            self.assertEqual(ticks, list(range(21)))
            spec = robot.spec()
            self.assertGreater(spec["achieved_rate_hz"], 0.0)
            self.assertGreaterEqual(spec["tick_jitter_ms"], 0.0)

    def test_second_client_is_rejected(self) -> None:
        with threepio.Robot(host="127.0.0.1", port=self.port, rate=15.0), self.assertRaises(threepio.SessionBusy):
            threepio.Robot(host="127.0.0.1", port=self.port, rate=15.0)


if __name__ == "__main__":
    unittest.main()
