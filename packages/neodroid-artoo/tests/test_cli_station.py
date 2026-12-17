"""The ``artoo`` CLI: TOML config, lazy backends, server loop and shutdown."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from argparse import Namespace
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import websockets
from artoo import cli
from artoo.config import POLICY_CAMERA_KEYS, CameraConfig, GripperConfig, RobotConfig
from artoo.factory import build_ports, close_ports, connect_ports
from artoo.manifest import station_manifest_dict
from neodroid_protocol import dumps
from neodroid_protocol.manifest import manifest_from_dict, validate_manifest

from tests.cli_helpers import _assert_missing_backend_fault
from tests.doubles import local_ports, station_config
from tests.support import free_port, hello_message, read_observation, receive_message

ROOT = Path(__file__).resolve().parents[3]
CONFIG_TEMPLATE = """
[server]
host = "127.0.0.1"
port = {port}
rate_hz = 100.0
action_timeout_s = 1.0

[robot]
backend = "{robot}"

[cameras]
"observation/wrist_image_left" = {{ backend = "{camera}", serial = 0, width = 320, height = 180 }}
"observation/exterior_image_1_left" = {{ backend = "{camera}", serial = 1, width = 320, height = 180 }}

[datasets]
root = "{datasets_root}"
port = 0
"""


def module_exists(name: str) -> bool:
    """True when ``name`` is importable; a missing parent package is not an error."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError):
        return False


HAS_FAKE_BACKENDS = all(
    module_exists(name) for name in ("artoo.hardware.fake_arm", "artoo.hardware.null_gripper", "artoo.cameras.fake")
)


def wait_for_port(port: int, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.02)
    raise AssertionError(f"artoo did not open port {port} within {timeout_s} s")


class TempConfigCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def config_file(self, port: int = 9090, robot: str = "fake", camera: str = "fake") -> Path:
        path = self.directory / "artoo.toml"
        text = CONFIG_TEMPLATE.format(
            port=port, robot=robot, camera=camera, datasets_root=str(self.directory / "datasets")
        )
        path.write_text(text, encoding="utf-8")
        return path


class TestMainConfigHandling(TempConfigCase):
    def run_main(self, path: Path) -> tuple[int, str]:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = cli.main(["--config", str(path)])
        return code, stderr.getvalue()

    def test_missing_file_exits_with_a_diagnostic(self) -> None:
        code, stderr = self.run_main(self.directory / "absent.toml")
        self.assertEqual(code, cli.EXIT_CONFIG)
        self.assertIn("cannot read config", stderr)

    def test_invalid_value_exits_with_a_diagnostic(self) -> None:
        code, stderr = self.run_main(self.config_file(port=0))
        self.assertEqual(code, cli.EXIT_CONFIG)
        self.assertIn("port", stderr)

    def test_unknown_robot_backend_is_rejected_by_validation(self) -> None:
        code, stderr = self.run_main(self.config_file(robot="nope"))
        self.assertEqual(code, cli.EXIT_CONFIG)
        self.assertIn("robot.backend", stderr)

    def test_missing_backend_module_becomes_a_retryable_fault(self) -> None:
        path = self.config_file(robot="franky")
        loaded = cli._load_station_config(Namespace(config=str(path), reset_joints=None))  # type: ignore[arg-type]
        self.assertNotIsInstance(loaded, list)
        _assert_missing_backend_fault(self, loaded)


class TestFactory(unittest.TestCase):
    def test_missing_module_is_a_problem_value(self) -> None:
        config = station_config()
        with mock.patch("artoo.factory.importlib.import_module", side_effect=ImportError("no fake arm")):
            result = build_ports(config)
        self.assertIsNone(result.ports)
        self.assertTrue(any("unavailable" in problem for problem in result.problems), result.problems)

    def test_unknown_backend_is_a_problem_value(self) -> None:
        config = station_config(robot=RobotConfig(backend="nope"))
        result = build_ports(config)
        self.assertIsNone(result.ports)
        self.assertTrue(any("unknown robot backend" in problem for problem in result.problems), result.problems)

    def test_backends_are_constructed_with_the_documented_keywords(self) -> None:
        calls: dict[str, dict[str, object]] = {}

        def spy(name: str) -> object:
            def factory(**kwargs: object) -> object:
                calls[name] = kwargs
                return object()

            return factory

        modules = {
            "artoo.hardware.fake_arm": SimpleNamespace(FakeArm=spy("fake_arm")),
            "artoo.hardware.franky_arm": SimpleNamespace(FrankyArm=spy("franky_arm")),
            "artoo.hardware.null_gripper": SimpleNamespace(NullGripper=spy("gripper")),
            "artoo.hardware.robotiq_gripper": SimpleNamespace(RobotiqGripper=spy("robotiq_gripper")),
            "artoo.cameras.fake": SimpleNamespace(FakeCamera=spy("fake_camera")),
            "artoo.cameras.zed": SimpleNamespace(ZedCamera=spy("zed_camera")),
        }
        zed = {key: CameraConfig(backend="zed") for key in POLICY_CAMERA_KEYS}
        with mock.patch("artoo.factory.importlib.import_module", side_effect=modules.__getitem__):
            self.assertIsNotNone(build_ports(station_config()).ports)
            self.assertIsNotNone(build_ports(station_config(robot=RobotConfig(), cameras=zed)).ports)
            self.assertIsNotNone(build_ports(station_config(gripper=GripperConfig(backend="robotiq"))).ports)
        self.assertEqual(calls["fake_arm"], {})
        self.assertEqual(calls["franky_arm"], {"ip": "172.16.0.2"})
        self.assertEqual(calls["fake_camera"], {"width": 320, "height": 180})
        self.assertEqual(calls["gripper"], {})
        self.assertEqual(calls["robotiq_gripper"], {"device_id": 9, "com_port": None, "speed": 150, "force": 100})
        self.assertIn("zed_camera", calls)

    def test_unknown_gripper_backend_is_a_problem_value(self) -> None:
        result = build_ports(station_config(gripper=GripperConfig(backend="nope")))
        self.assertIsNone(result.ports)
        self.assertTrue(any("unknown gripper backend" in problem for problem in result.problems), result.problems)

    def test_importing_factory_imports_no_backend_or_sdk(self) -> None:
        code = (
            "import sys\n"
            "import artoo.factory\n"
            "banned = [m for m in sys.modules if m == 'franky' or m == 'pyzed'"
            " or m.startswith('artoo.hardware.fake_arm') or m.startswith('artoo.cameras')]\n"
            "raise SystemExit(1 if banned else 0)\n"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=60)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    @unittest.skipUnless(HAS_FAKE_BACKENDS, "W1/W2 fake backends not merged yet")
    def test_fake_backends_build_and_connect(self) -> None:
        config = station_config()
        result = build_ports(config)
        self.assertEqual(result.problems, ())
        assert result.ports is not None
        try:
            self.assertEqual(connect_ports(result.ports), [])
        finally:
            close_ports(result.ports)


class TestResetJointsOverride(unittest.TestCase):
    def test_override_is_parsed_and_validated(self) -> None:
        config = station_config()
        import json

        from artoo import droid

        good = cli._apply_reset_override(config, Namespace(reset_joints=json.dumps(list(droid.RESET_JOINTS))))
        self.assertNotIsInstance(good, list)
        self.assertEqual(tuple(good.robot.reset_joints), tuple(float(x) for x in droid.RESET_JOINTS))
        bad_json = cli._apply_reset_override(config, Namespace(reset_joints="not json"))
        out_of_limits = cli._apply_reset_override(config, Namespace(reset_joints="[9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]"))
        self.assertTrue(isinstance(bad_json, list) and bad_json)
        self.assertTrue(isinstance(out_of_limits, list) and out_of_limits)


class TestServeStation(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.config = station_config(port=free_port())
        self.ports = local_ports()
        for camera in self.ports.cameras.values():
            camera.open()
        self.manifest = station_manifest_dict(self.config)
        self.station_ports = self.ports.as_station_ports()
        self.stop = asyncio.Event()

    async def _wait_for_port(self, port: int) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10.0
        while loop.time() < deadline:
            if await loop.run_in_executor(None, _port_open, port):
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"serve_station did not open port {port}")

    async def test_serves_a_session_and_stops_cleanly(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            task = asyncio.create_task(cli.serve_station(self.config, self.station_ports, self.manifest, self.stop))
            await self._wait_for_port(self.config.server.port)
            websocket = await websockets.connect(f"ws://127.0.0.1:{self.config.server.port}", ping_interval=None)
            self.addAsyncCleanup(websocket.close)
            await websocket.send(dumps(hello_message()))
            welcome = await receive_message(websocket)
            manifest = manifest_from_dict(welcome["manifest"])
            self.assertEqual(validate_manifest(manifest), [])
            await websocket.send(dumps({"type": "reset", "seq": 0}))
            observation = await read_observation(websocket, manifest)
            await websocket.send(dumps({"type": "step", "seq": 1, "action": [0.0] * 8}))
            observation = await read_observation(websocket, manifest)
            self.assertEqual(observation.data["tick"], 1)
            self.stop.set()
            self.assertEqual(await asyncio.wait_for(task, timeout=10.0), 0)
        self.assertIn("stopped", stderr.getvalue())
        self.assertTrue(self.ports.arm.closed)
        self.assertTrue(all(camera.closed for camera in self.ports.cameras.values()))
        self.assertTrue(self.ports.gripper.closed)


class TestSignalHandlers(unittest.TestCase):
    def test_sigint_and_sigterm_are_installed(self) -> None:
        handlers: dict[int, object] = {}
        loop = SimpleNamespace(add_signal_handler=lambda signum, callback: handlers.__setitem__(signum, callback))
        stop = asyncio.Event()
        cli.install_signal_handlers(loop, stop)  # type: ignore[arg-type]
        self.assertEqual(set(handlers), {signal.SIGINT, signal.SIGTERM})
        handlers[signal.SIGTERM]()  # type: ignore[operator]
        self.assertTrue(stop.is_set())

    def test_unavailable_signal_handlers_are_ignored(self) -> None:
        def refuse(signum: int, callback: object) -> None:
            raise NotImplementedError

        stop = asyncio.Event()
        cli.install_signal_handlers(SimpleNamespace(add_signal_handler=refuse), stop)  # type: ignore[arg-type]
        self.assertFalse(stop.is_set())


@unittest.skipUnless(HAS_FAKE_BACKENDS, "W1/W2 fake backends not merged yet")
class TestSigtermSubprocess(TempConfigCase):
    def test_sigterm_exits_zero_and_keeps_protocol_data_off_stdout(self) -> None:
        port = free_port()
        path = self.config_file(port=port)
        process = subprocess.Popen(
            [sys.executable, "-m", "artoo.cli", "--config", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            wait_for_port(port)
            self.assertIsNone(process.poll())
        finally:
            process.terminate()
            stdout, stderr = process.communicate(timeout=10.0)
        self.assertEqual(process.returncode, 0)
        self.assertEqual(stdout, b"")
        self.assertIn(b"artoo:", stderr)


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


if __name__ == "__main__":
    unittest.main()
