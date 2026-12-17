"""Shared harness for the session recording tests: real Session, fake station and writer."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import websockets
from artoo.cli import session_timing
from artoo.manifest import build_station_manifest
from artoo.recording.recorder import Recorder
from artoo.session import Session, SingleSessionServer
from neodroid_protocol import dumps, manifest_to_dict
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.server import serve

from tests.doubles import station_config
from tests.recording_doubles import FakeWriters, RecordingStation, fake_frame, recorder_config
from tests.support import free_port, hello_message, read_observation, receive_message


class RecordingSessionCase(unittest.IsolatedAsyncioTestCase):
    rate_hz = 15.0
    action_timeout_s = 1.0

    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "datasets"
        self.station = RecordingStation()
        self.writers = FakeWriters()
        self.config = station_config(port=free_port(), rate_hz=self.rate_hz, action_timeout_s=self.action_timeout_s)
        self.manifest = build_station_manifest(self.config)
        self.recorder = Recorder(recorder_config(self.root), self.writers, fake_frame)
        server = SingleSessionServer(self._new_session)
        self._stack = AsyncExitStack()
        self.server = await self._stack.enter_async_context(
            serve(server.handler, "127.0.0.1", 0, ping_interval=None, ping_timeout=None)
        )
        self.port = int(self.server.sockets[0].getsockname()[1])

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()

    def _new_session(self) -> Session:
        return Session(
            self.station, manifest_to_dict(self.manifest), session_timing(self.config), recorder=self.recorder
        )

    async def connect(self) -> ClientConnection:
        websocket = await websockets.connect(f"ws://127.0.0.1:{self.port}", ping_interval=None)
        self.addAsyncCleanup(websocket.close)
        await websocket.send(dumps(hello_message()))
        await receive_message(websocket)
        return websocket

    async def reset(self, websocket: ClientConnection, seq: int = 0) -> Any:
        await websocket.send(dumps({"type": "reset", "seq": seq}))
        return await read_observation(websocket, self.manifest)

    async def step(self, websocket: ClientConnection, seq: int, action: Any = None, mode: str | None = None) -> Any:
        message: dict[str, Any] = {"type": "step", "seq": seq, "action": action}
        if mode is not None:
            message["action_mode"] = mode
        await websocket.send(dumps(message))
        return await read_observation(websocket, self.manifest)

    async def spec(self, websocket: ClientConnection, seq: int) -> dict[str, Any]:
        await websocket.send(dumps({"type": "spec", "seq": seq}))
        return await receive_message(websocket)

    async def record_start(
        self,
        websocket: ClientConnection,
        seq: int,
        dataset: str = "demo",
        task: str = "pick up the block",
        fmt: str = "v3.0",
    ) -> dict[str, Any]:
        message = {"type": "record_start", "seq": seq, "dataset": dataset, "task": task, "format": fmt}
        await websocket.send(dumps(message))
        return await receive_message(websocket)

    async def record_stop(self, websocket: ClientConnection, seq: int, outcome: str = "success") -> dict[str, Any]:
        await websocket.send(dumps({"type": "record_stop", "seq": seq, "outcome": outcome}))
        return await receive_message(websocket)

    async def record_discard(self, websocket: ClientConnection, seq: int) -> dict[str, Any]:
        await websocket.send(dumps({"type": "record_discard", "seq": seq}))
        return await receive_message(websocket)

    async def expect_recording_error(
        self, websocket: ClientConnection, code: str, request_seq: int | None = None
    ) -> dict[str, Any]:
        message = await receive_message(websocket)
        self.assertEqual(message["type"], "recording_error")
        self.assertEqual(message["code"], code)
        self.assertTrue(message["message"])
        if request_seq is not None:
            self.assertEqual(message["request_seq"], request_seq)
        return message

    async def expect_error(self, websocket: ClientConnection, code: str, recoverable: bool = False) -> dict[str, Any]:
        message = await receive_message(websocket)
        while message["type"] == "status":
            message = await receive_message(websocket)
        self.assertEqual(message["type"], "error")
        self.assertEqual(message["code"], code)
        self.assertEqual(message["recoverable"], recoverable)
        return message

    async def wait_until(self, predicate: Any, timeout_s: float = 2.0) -> None:
        deadline = asyncio.get_running_loop().time() + timeout_s
        while asyncio.get_running_loop().time() < deadline:
            if predicate():
                return
            await asyncio.sleep(0.005)
        self.fail("condition was not met in time")

    def completed_episodes(self) -> list[Any]:
        return [episode for writer in self.writers.writers for episode in writer.episodes]
