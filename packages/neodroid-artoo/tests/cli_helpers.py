"""Shared helper for the CLI always-on/fault tests."""

from __future__ import annotations

import asyncio
import unittest

import websockets
from artoo import cli
from artoo.manifest import station_manifest_dict
from neodroid_protocol import dumps

from tests.support import hello_message, receive_message


def _assert_missing_backend_fault(case: unittest.TestCase, config: object) -> None:
    manifest = station_manifest_dict(config)
    backend = cli.HardwareBackend(config)
    error = ImportError("No module named 'artoo.hardware.franky_arm'")
    stop = asyncio.Event()

    async def run() -> int:
        with unittest.mock.patch("artoo.factory.importlib.import_module", side_effect=error):
            return await cli.serve_lifecycle(config, backend, manifest, stop)

    async def scenario() -> None:
        task = asyncio.create_task(run())
        deadline = asyncio.get_running_loop().time() + 10.0
        while asyncio.get_running_loop().time() < deadline:
            if await asyncio.get_running_loop().run_in_executor(None, _port_open, config.server.port):
                break
            await asyncio.sleep(0.01)
        websocket = await websockets.connect(f"ws://127.0.0.1:{config.server.port}", ping_interval=None)
        try:
            await websocket.send(dumps(hello_message()))
            await receive_message(websocket)
            await websocket.send(dumps({"type": "reset", "seq": 0}))
            message = await receive_message(websocket)
            case.assertEqual(message["code"], "hardware_fault")
            case.assertTrue(message["recoverable"])
        finally:
            await websocket.close()
        stop.set()
        case.assertEqual(await asyncio.wait_for(task, timeout=10.0), 0)

    asyncio.run(scenario())


def _port_open(port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0
