"""Shared fixtures for the artoo tests: an in-process station and a scripted client."""

from __future__ import annotations

import socket
import unittest
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from typing import Any

import websockets
from artoo.config import MockConfig
from artoo.manifest import build_manifest
from artoo.mock import MockStation
from neodroid_protocol import decode_frame, dumps, loads, manifest_to_dict
from neodroid_protocol.types import FrameHeader, Manifest
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.server import Server, serve
from websockets.exceptions import ConnectionClosed

FAST_RATE_HZ = 100.0
FAST_TIMEOUT_S = 1.0


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def fast_config(**overrides: Any) -> MockConfig:
    values: dict[str, Any] = {"rate_hz": FAST_RATE_HZ, "action_timeout_s": FAST_TIMEOUT_S}
    values.update(overrides)
    return replace(MockConfig(), **values)


def hello_message(version: str = "1.0") -> dict[str, Any]:
    return {
        "type": "hello",
        "api_version": version,
        "client": {"name": "artoo-tests", "version": "0.0.0"},
        "rate_hz": FAST_RATE_HZ,
        "config": {"image_width": 320, "image_height": 180},
    }


@dataclass(frozen=True)
class Observation:
    message: dict[str, Any]
    images: dict[str, bytes]
    frames: tuple[FrameHeader, ...]
    statuses: tuple[dict[str, Any], ...]

    @property
    def data(self) -> dict[str, Any]:
        return self.message["data"]


async def receive_message(websocket: ClientConnection) -> dict[str, Any]:
    return loads(await websocket.recv())


async def read_observation(websocket: ClientConnection, manifest: Manifest) -> Observation:
    statuses: list[dict[str, Any]] = []
    message = await receive_message(websocket)
    while message["type"] == "status":
        statuses.append(message)
        message = await receive_message(websocket)
    if message["type"] != "observation":
        raise AssertionError(f"expected an observation, got {message!r}")
    frames: list[FrameHeader] = []
    images: dict[str, bytes] = {}
    for _ in manifest.cameras:
        header, payload = decode_frame(await websocket.recv())
        frames.append(header)
        images[header.key] = payload
    return Observation(message=message, images=images, frames=tuple(frames), statuses=tuple(statuses))


class StationTestCase(unittest.IsolatedAsyncioTestCase):
    """Starts a mock station on an ephemeral port and offers a scripted client."""

    rate_hz = FAST_RATE_HZ
    action_timeout_s = FAST_TIMEOUT_S

    async def asyncSetUp(self) -> None:
        self.config = fast_config(rate_hz=self.rate_hz, action_timeout_s=self.action_timeout_s)
        self.manifest = build_manifest(self.config)
        station = MockStation(self.config, manifest_to_dict(self.manifest))
        self._stack = AsyncExitStack()
        self.server: Server = await self._stack.enter_async_context(
            serve(station.handler, "127.0.0.1", 0, ping_interval=None, ping_timeout=None)
        )
        self.port = int(self.server.sockets[0].getsockname()[1])

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()

    async def connect(self) -> ClientConnection:
        websocket = await websockets.connect(f"ws://127.0.0.1:{self.port}", ping_interval=None)
        self.addAsyncCleanup(websocket.close)
        return websocket

    async def hello(self, websocket: ClientConnection, version: str = "1.0") -> dict[str, Any]:
        await websocket.send(dumps(hello_message(version)))
        return await receive_message(websocket)

    async def reset(self, websocket: ClientConnection, seq: int = 0) -> Observation:
        await websocket.send(dumps({"type": "reset", "seq": seq}))
        return await read_observation(websocket, self.manifest)

    async def step(self, websocket: ClientConnection, seq: int, action: Any) -> Observation:
        await websocket.send(dumps({"type": "step", "seq": seq, "action": action}))
        return await read_observation(websocket, self.manifest)

    async def spec(self, websocket: ClientConnection, seq: int) -> dict[str, Any]:
        await websocket.send(dumps({"type": "spec", "seq": seq}))
        return await receive_message(websocket)

    async def expect_error(self, websocket: ClientConnection, code: str) -> dict[str, Any]:
        message = await receive_message(websocket)
        self.assertEqual(message["type"], "error")
        self.assertEqual(message["code"], code)
        self.assertFalse(message["recoverable"])
        with self.assertRaises(ConnectionClosed):
            await websocket.recv()
        return message

    async def expect_closed(self, websocket: ClientConnection) -> None:
        with self.assertRaises(ConnectionClosed):
            await websocket.recv()
