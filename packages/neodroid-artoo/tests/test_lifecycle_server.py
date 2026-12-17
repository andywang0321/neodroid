"""The lifecycle-managed server: handshake before warm, busy client, faults."""

from __future__ import annotations

import asyncio
import threading
import unittest
from collections.abc import Sequence
from contextlib import AsyncExitStack
from typing import Any

import websockets
from artoo.hardware.contract import HardwareFault
from artoo.lifecycle import LifecycleConfig, LifecycleManager, LifecycleState
from artoo.lifecycle_server import LifecycleServer
from artoo.manifest import build_station_manifest
from artoo.mock import MockStationPort
from artoo.session_support import SessionTiming
from neodroid_protocol import dumps, manifest_to_dict
from websockets.asyncio.server import serve

from tests.doubles import station_config
from tests.support import free_port, hello_message, read_observation, receive_message


class Clock:
    def __init__(self) -> None:
        self.time = 0.0

    def now(self) -> float:
        return self.time

    async def sleep(self, seconds: float) -> None:
        self.time += seconds
        await asyncio.sleep(0)


class Backend:
    def __init__(self, station: Any) -> None:
        self.station_obj = station
        self.connect_count = 0
        self.close_count = 0
        self.park_count = 0
        self.pause_count = 0
        self.resume_count = 0
        self.gate: threading.Event | None = None

    def connect(self) -> Sequence[str]:
        self.connect_count += 1
        if self.gate is not None:
            self.gate.wait(2.0)
        return []

    def close(self) -> None:
        self.close_count += 1

    def station(self) -> Any:
        return self.station_obj

    def park(self) -> Sequence[str]:
        self.park_count += 1
        return []

    def pause_cameras(self) -> None:
        self.pause_count += 1

    def resume_cameras(self) -> None:
        self.resume_count += 1

    def spec(self) -> dict[str, Any]:
        return {"action_normalizations": 0}


class FaultyStation(MockStationPort):
    def reset(self) -> HardwareFault:
        return HardwareFault(kind="connection", message="arm unavailable")


class LifecycleServerCase(unittest.IsolatedAsyncioTestCase):
    station: MockStationPort
    cadence = "clock"

    async def asyncSetUp(self) -> None:
        self.station = MockStationPort(320, 180)
        self.backend = Backend(self.station)
        self.clock = Clock()
        config = LifecycleConfig(warm_on_boot=False, idle_grace_s=300.0, connect_timeout_s=1.0)
        self.manager = LifecycleManager(self.backend, config, self.clock.now, self.clock.sleep)
        self.manifest = build_station_manifest(station_config(port=free_port()))
        timing = SessionTiming(100.0, 1.0, self.cadence)
        server = LifecycleServer(self.manager, manifest_to_dict(self.manifest), timing)
        self._stack = AsyncExitStack()
        self.server = await self._stack.enter_async_context(
            serve(server.handler, "127.0.0.1", 0, ping_interval=None, ping_timeout=None)
        )
        self.port = int(self.server.sockets[0].getsockname()[1])

    async def asyncTearDown(self) -> None:
        await self.manager.shutdown()
        await self._stack.aclose()

    async def connect(self) -> Any:
        websocket = await websockets.connect(f"ws://127.0.0.1:{self.port}", ping_interval=None)
        self.addAsyncCleanup(websocket.close)
        return websocket

    async def hello(self, websocket: Any) -> dict[str, Any]:
        await websocket.send(dumps(hello_message()))
        return await receive_message(websocket)


class TestCompatibility(LifecycleServerCase):
    async def test_a_current_client_runs(self) -> None:
        websocket = await self.connect()
        welcome = await self.hello(websocket)
        self.assertEqual(welcome["api_version"], "2.0")
        await websocket.send(dumps({"type": "reset", "seq": 0}))
        observation = await read_observation(websocket, self.manifest)
        self.assertEqual(observation.data["tick"], 0)
        await websocket.send(dumps({"type": "step", "seq": 1, "action": [0.0] * 8}))
        step = await read_observation(websocket, self.manifest)
        self.assertEqual(step.data["tick"], 1)

    async def test_an_old_api_version_is_rejected(self) -> None:
        websocket = await self.connect()
        await websocket.send(dumps(hello_message("1.0")))
        error = await receive_message(websocket)
        self.assertEqual(error["type"], "error")
        self.assertEqual(error["code"], "api_version")


class TestColdConnect(LifecycleServerCase):
    async def test_welcome_arrives_before_the_hardware_is_warm(self) -> None:
        self.backend.gate = threading.Event()
        websocket = await self.connect()
        welcome = await self.hello(websocket)
        self.assertEqual(welcome["type"], "welcome")
        self.assertEqual(self.manager.state, LifecycleState.WARMING)
        await websocket.send(dumps({"type": "reset", "seq": 0}))
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(websocket.recv(), timeout=0.05)
        self.backend.gate.set()
        observation = await read_observation(websocket, self.manifest)
        self.assertEqual(observation.data["tick"], 0)
        self.assertEqual(self.manager.state, LifecycleState.ACTIVE)

    async def test_spec_reports_lifecycle_before_reset(self) -> None:
        self.backend.gate = threading.Event()
        websocket = await self.connect()
        await self.hello(websocket)
        await websocket.send(dumps({"type": "spec", "seq": 0}))
        response = await receive_message(websocket)
        self.assertEqual(response["type"], "spec_response")
        self.assertEqual(response["data"]["lifecycle"]["state"], "warming")
        self.assertEqual(response["data"]["achieved_rate_hz"], 0.0)
        self.backend.gate.set()


class TestBusy(LifecycleServerCase):
    async def test_second_client_gets_session_busy(self) -> None:
        first = await self.connect()
        await self.hello(first)
        second = await self.connect()
        error = await receive_message(second)
        self.assertEqual(error["code"], "session_busy")
        self.assertFalse(error["recoverable"])


class TestHardwareFault(LifecycleServerCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.station = FaultyStation(320, 180)
        self.backend.station_obj = self.station

    async def test_reset_fault_is_retryable_hardware_fault(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await websocket.send(dumps({"type": "reset", "seq": 0}))
        error = await receive_message(websocket)
        self.assertEqual(error["code"], "hardware_fault")
        self.assertTrue(error["recoverable"])
        await self._await_state(LifecycleState.FAULT)
        self.assertEqual(self.backend.park_count, 0)
        self.assertEqual(self.backend.close_count, 1)

    async def _await_state(self, state: LifecycleState, timeout_s: float = 1.0) -> None:
        """The session's gate.release() runs after the error is sent; wait for the state."""
        deadline = asyncio.get_running_loop().time() + timeout_s
        while self.manager.state is not state and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
        self.assertEqual(self.manager.state, state)


class TestClientPacedSession(LifecycleServerCase):
    cadence = "client"

    async def test_a_late_step_has_no_late_action_and_spec_reports_the_cadence(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await websocket.send(dumps({"type": "reset", "seq": 0}))
        await read_observation(websocket, self.manifest)
        await asyncio.sleep(2.5 / 100.0)
        await websocket.send(dumps({"type": "step", "seq": 1, "action": [0.0] * 8}))
        observation = await read_observation(websocket, self.manifest)
        self.assertEqual(observation.data["tick"], 1)
        self.assertEqual(observation.data["warnings"], [])
        self.assertEqual(observation.statuses, ())
        await websocket.send(dumps({"type": "spec", "seq": 2}))
        spec = await receive_message(websocket)
        self.assertEqual((spec["data"]["cadence"], spec["data"]["late_actions"]), ("client", 0))
