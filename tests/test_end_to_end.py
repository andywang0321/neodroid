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
import tempfile
import time
import unittest
from pathlib import Path

import artoo  # noqa: F401
from threepio import Robot, SessionBusy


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
    raise AssertionError(f"station did not open port {port} within {timeout_s} s")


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
            self.assertIn("observation/joint_target", obs)
            target = obs["observation/joint_target"]
            self.assertEqual((target.shape, target.dtype), ((7,), "float32"))
            ticks = [obs["neodroid/tick"]]
            for _ in range(20):
                obs = robot.step([0.0] * 8)
                ticks.append(obs["neodroid/tick"])
            self.assertEqual(ticks, list(range(21)))
            self.assertEqual(obs["observation/joint_target"].shape, (7,))
            spec = robot.spec()
            self.assertGreater(spec["achieved_rate_hz"], 0.0)
            self.assertTrue(spec["tick_jitter_ms"] >= 0.0)
            self.assertEqual(spec["cadence"], "clock")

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


def fake_station_config(directory: Path, port: int) -> Path:
    """A real-station TOML that selects the deterministic fake backends."""
    path = directory / "artoo.toml"
    path.write_text(
        "\n".join(
            [
                "[server]",
                'host = "127.0.0.1"',
                f"port = {port}",
                "rate_hz = 15.0",
                "action_timeout_s = 2.0",
                "",
                "[robot]",
                'backend = "fake"',
                'ip = "172.16.0.2"',
                "",
                "[cameras]",
                '"observation/wrist_image_left" = { backend = "fake", serial = 0, width = 320, height = 180 }',
                '"observation/exterior_image_1_left" = { backend = "fake", serial = 0, width = 320, height = 180 }',
                "",
                "[datasets]",
                f'root = "{directory / "datasets"}"',
                "port = 0",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


class TestRealStationWithFakeBackends(unittest.TestCase):
    """The M1 CLI path: factory, real station session, and the client."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.port = free_port()
        config = fake_station_config(Path(self.tmp.name), self.port)
        self.process = subprocess.Popen(
            [sys.executable, "-m", "artoo.cli", "--config", str(config)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        wait_for_port(self.port)

    def tearDown(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.communicate(timeout=10)
        except subprocess.TimeoutExpired:  # pragma: no cover
            self.process.kill()
            self.process.communicate()

    def test_serves_reset_steps_and_a_second_reset_with_live_cameras(self) -> None:
        with Robot(host="127.0.0.1", port=self.port, rate=15.0, timeout=30.0) as robot:
            first = robot.reset()
            self.assertEqual(first["neodroid/tick"], 0)
            for _ in range(10):
                step = robot.step([0.0] * 8)
            self.assertEqual(step["neodroid/tick"], 10)
            frames = {key: step[key] for key in robot.manifest.cameras}
            self.assertEqual(len(frames), 2)
            for frame in frames.values():
                self.assertEqual((frame.shape, frame.dtype), ((180, 320, 3), "uint8"))
            self.assertTrue(all(step[key].tobytes() != first[key].tobytes() for key in frames))
            spec = robot.spec()
            self.assertEqual(spec["control_rate_hz"], 15.0)
            self.assertGreater(spec["achieved_rate_hz"], 0.0)
            second = robot.reset()  # position <-> torque control switch must survive
            self.assertEqual(second["neodroid/tick"], 0)
        self.process.terminate()
        self.process.communicate(timeout=10)
        self.assertEqual(self.process.returncode, 0)


if __name__ == "__main__":
    unittest.main()
