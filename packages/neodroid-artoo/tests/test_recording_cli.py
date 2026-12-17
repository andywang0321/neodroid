"""CLI wiring: the dataset service runs beside the lifecycle server and the recorder is per session."""

from __future__ import annotations

import asyncio
import io
import json
import socket
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import websockets
from artoo import cli
from artoo.datasets_config import DatasetsConfig
from artoo.manifest import build_station_manifest, station_manifest_dict
from neodroid_protocol import dumps

from tests.dataset_fixtures import write_dataset
from tests.doubles import local_ports, station_config
from tests.support import free_port, hello_message, receive_message


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


async def wait_for_port(port: int, timeout_s: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        if await asyncio.to_thread(_port_open, port):
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"port {port} did not open within {timeout_s} s")


class TestServeStationWithDatasets(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "datasets"
        self.root.mkdir()
        write_dataset(self.root, "alpha", "v2.1")
        self.ports = local_ports()
        for camera in self.ports.cameras.values():
            camera.open()
        self.stop = asyncio.Event()
        self.config = station_config(
            port=free_port(),
            rate_hz=100.0,
            datasets=DatasetsConfig(
                root=str(self.root),
                host="127.0.0.1",
                port=free_port(),
                min_free_gb=0.0001,
                abort_free_gb=0.00005,
            ),
        )

    async def _hello(self, port: int) -> tuple[Any, dict[str, Any]]:
        websocket = await websockets.connect(f"ws://127.0.0.1:{port}", ping_interval=None)
        self.addAsyncCleanup(websocket.close)
        await websocket.send(dumps(hello_message()))
        return websocket, await receive_message(websocket)

    async def test_service_runs_beside_the_station_and_the_session_recorder_is_wired(self) -> None:
        manifest = station_manifest_dict(self.config)
        task = asyncio.create_task(cli.serve_station(self.config, self.ports.as_station_ports(), manifest, self.stop))
        self.addAsyncCleanup(_stop_task, task)
        await wait_for_port(self.config.server.port)
        await wait_for_port(self.config.datasets.port)
        with urlopen(f"http://127.0.0.1:{self.config.datasets.port}/datasets", timeout=5.0) as response:
            listed = json.loads(response.read())
        self.assertEqual([item["name"] for item in listed["datasets"]], ["alpha"])
        websocket, welcome = await self._hello(self.config.server.port)
        self.assertIn("datasets", welcome["manifest"]["capabilities"])
        self.assertIn("record", welcome["manifest"]["capabilities"])
        self.assertEqual(
            welcome["manifest"]["recording"],
            {"formats": ["v2.1", "v3.0"], "datasets_port": self.config.datasets.port},
        )
        await websocket.send(dumps({"type": "spec", "seq": 0}))
        spec = await receive_message(websocket)
        self.assertEqual(spec["data"]["recording"], {"active": False, "dataset": None, "format": None})
        message = {"type": "record_start", "seq": 1, "dataset": "alpha", "task": "t", "format": "v2.1"}
        await websocket.send(dumps(message))
        reply = await receive_message(websocket)
        self.assertEqual((reply["type"], reply["code"]), ("recording_error", "invalid_request"))
        self.assertIn("prior reset", reply["message"])
        await websocket.close()
        self.stop.set()
        self.assertEqual(await asyncio.wait_for(task, timeout=10.0), 0)
        self.assertFalse(await asyncio.to_thread(_port_open, self.config.datasets.port))

    async def test_datasets_port_zero_disables_the_service_and_the_capability(self) -> None:
        config = station_config(port=free_port(), rate_hz=100.0)  # station_config defaults datasets.port to 0
        manifest = station_manifest_dict(config)
        task = asyncio.create_task(cli.serve_station(config, self.ports.as_station_ports(), manifest, self.stop))
        self.addAsyncCleanup(_stop_task, task)
        await wait_for_port(config.server.port)
        websocket, welcome = await self._hello(config.server.port)
        self.assertNotIn("datasets", welcome["manifest"]["capabilities"])
        self.assertIn("record", welcome["manifest"]["capabilities"])
        self.assertEqual(welcome["manifest"]["recording"]["datasets_port"], 0)
        await websocket.send(dumps({"type": "spec", "seq": 0}))
        spec = await receive_message(websocket)
        self.assertEqual(spec["data"]["recording"], {"active": False, "dataset": None, "format": None})
        await websocket.close()
        self.stop.set()
        self.assertEqual(await asyncio.wait_for(task, timeout=10.0), 0)

    async def test_dataset_bind_failure_is_reported_and_the_station_does_not_serve(self) -> None:
        with socket.socket() as blocker:
            blocker.bind(("127.0.0.1", 0))
            blocker.listen(1)
            occupied = int(blocker.getsockname()[1])
            config = station_config(
                port=free_port(),
                rate_hz=100.0,
                datasets=DatasetsConfig(
                    root=str(self.root),
                    host="127.0.0.1",
                    port=occupied,
                    min_free_gb=0.0001,
                    abort_free_gb=0.00005,
                ),
            )
            manifest = station_manifest_dict(config)
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = await asyncio.wait_for(
                    cli.serve_station(config, self.ports.as_station_ports(), manifest, self.stop), timeout=10.0
                )
        self.assertEqual(code, cli.EXIT_STARTUP)
        self.assertIn("cannot serve datasets", stderr.getvalue())
        self.assertFalse(_port_open(config.server.port))


class TestStationManifestRecording(unittest.TestCase):
    def test_the_hardware_manifest_advertises_record_and_datasets(self) -> None:
        config = station_config(port=free_port(), datasets=DatasetsConfig(root="/tmp/x", port=9091))
        manifest = build_station_manifest(config)
        self.assertIn("record", manifest.capabilities)
        self.assertIn("datasets", manifest.capabilities)
        self.assertEqual(manifest.recording.formats, ("v2.1", "v3.0"))
        self.assertEqual(manifest.recording.datasets_port, 9091)
        self.assertEqual(tuple(manifest.action_modes), ("joint_velocity", "cartesian_velocity"))

    def test_port_zero_disables_only_the_dataset_capability(self) -> None:
        config = station_config(port=free_port(), datasets=DatasetsConfig(root="/tmp/x", port=0))
        manifest = build_station_manifest(config)
        self.assertEqual(manifest.capabilities, ("reset", "step", "spec", "record"))
        self.assertEqual(manifest.recording.datasets_port, 0)


async def _stop_task(task: asyncio.Task[int]) -> None:
    if not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


if __name__ == "__main__":
    unittest.main()
