"""Station cadence: clock-paced (default) or client-paced ``[server] cadence``.

In client mode the station applies each action on arrival and answers
immediately; the client owns the period. Clock mode is unchanged.
"""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from contextlib import AsyncExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any

import websockets
from artoo.cli import session_timing, station_settings
from artoo.config import ServerConfig, StationConfig, load_config, parse_station_config, station_config_problems
from artoo.manifest import build_station_manifest
from artoo.session import Session, SingleSessionServer
from artoo.station import HardwareStation
from neodroid_protocol import dumps, manifest_to_dict
from websockets.asyncio.server import serve

from tests.doubles import local_ports, station_config
from tests.support import hello_message, read_observation, receive_message

ZERO_ACTION = [0.0] * 8
CADENCE = "cadence"
CLOCK = "clock"
CLIENT = "client"


def with_cadence(config: StationConfig, cadence: str) -> StationConfig:
    """``config`` with a different ``[server] cadence``."""
    return replace(config, server=replace(config.server, cadence=cadence))


class TestCadenceConfig(unittest.TestCase):
    def test_default_is_clock(self) -> None:
        self.assertEqual(ServerConfig().cadence, CLOCK)
        config, problems = parse_station_config({})
        self.assertEqual(problems, [])
        self.assertEqual(config.server.cadence, CLOCK)
        self.assertEqual(session_timing(config).cadence, CLOCK)

    def test_parse_client_cadence(self) -> None:
        config, problems = parse_station_config({"server": {CADENCE: CLIENT}})
        self.assertEqual(problems, [])
        self.assertEqual(config.server.cadence, CLIENT)

    def test_bad_value_is_a_problem(self) -> None:
        _, problems = parse_station_config({"server": {CADENCE: "nope"}})
        self.assertIn("server.cadence must be one of ['clock', 'client'], got 'nope'", problems)

    def test_non_string_value_is_a_problem(self) -> None:
        _, problems = parse_station_config({"server": {CADENCE: 1}})
        self.assertIn("server.cadence must be a string", problems)

    def test_validation_rejects_a_bad_value(self) -> None:
        problems = station_config_problems(with_cadence(station_config(), "nope"))
        self.assertIn("server.cadence must be one of ['clock', 'client'], got 'nope'", problems)

    def test_load_config_reads_the_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artoo.toml"
            path.write_text('[server]\ncadence = "client"\n', encoding="utf-8")
            loaded = load_config(path)
        assert loaded.config is not None
        self.assertEqual(loaded.problems, ())
        self.assertEqual(loaded.config.server.cadence, CLIENT)
        self.assertEqual(session_timing(loaded.config).cadence, CLIENT)


class ClientPacedSessionCase(unittest.IsolatedAsyncioTestCase):
    """The single-session server serving a client-paced hardware station."""

    async def asyncSetUp(self) -> None:
        self.ports = local_ports()
        for camera in self.ports.cameras.values():
            camera.open()
        self.config = with_cadence(station_config(rate_hz=2.0, action_timeout_s=5.0), CLIENT)
        self.manifest = build_station_manifest(self.config)
        settings = station_settings(self.config)
        self.station = HardwareStation(self.ports.arm, self.ports.cameras, self.ports.gripper, settings)
        server = SingleSessionServer(self._new_session)
        self._stack = AsyncExitStack()
        self.server = await self._stack.enter_async_context(
            serve(server.handler, "127.0.0.1", 0, ping_interval=None, ping_timeout=None)
        )
        self.port = int(self.server.sockets[0].getsockname()[1])

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        self.station.close()

    def _new_session(self) -> Session:
        return Session(self.station, manifest_to_dict(self.manifest), session_timing(self.config))

    async def connect(self) -> Any:
        websocket = await websockets.connect(f"ws://127.0.0.1:{self.port}", ping_interval=None)
        self.addAsyncCleanup(websocket.close)
        return websocket

    async def hello(self, websocket: Any) -> None:
        await websocket.send(dumps(hello_message()))
        await receive_message(websocket)

    async def reset(self, websocket: Any) -> Any:
        await websocket.send(dumps({"type": "reset", "seq": 0}))
        return await read_observation(websocket, self.manifest)

    async def step(self, websocket: Any, seq: int) -> Any:
        await websocket.send(dumps({"type": "step", "seq": seq, "action": ZERO_ACTION}))
        return await read_observation(websocket, self.manifest)

    async def spec(self, websocket: Any, seq: int) -> dict[str, Any]:
        await websocket.send(dumps({"type": "spec", "seq": seq}))
        return await receive_message(websocket)


class TestClientPacedSession(ClientPacedSessionCase):
    async def test_step_returns_immediately_instead_of_waiting_for_the_grid(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        started = asyncio.get_running_loop().time()
        observation = await self.step(websocket, 1)
        elapsed = asyncio.get_running_loop().time() - started
        self.assertEqual(observation.data["tick"], 1)
        self.assertLess(elapsed, 0.3, "client cadence must not sleep to a 2 Hz grid")

    async def test_a_late_step_has_no_late_action_warning_and_spec_reports_the_cadence(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        await asyncio.sleep(2.5 / self.config.server.rate_hz)
        observation = await self.step(websocket, 1)
        self.assertEqual(observation.data["warnings"], [])
        self.assertEqual(observation.statuses, ())
        spec = await self.spec(websocket, 2)
        self.assertEqual(spec["data"]["late_actions"], 0)
        self.assertEqual(spec["data"]["cadence"], CLIENT)
