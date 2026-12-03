"""artoo mock station: the asyncio WebSocket server and command surface.

The listeners serve one session at a time (contract §9); the session module
owns the protocol and this module owns ownership, startup and shutdown.
Protocol data never reaches stdout: logs go to stderr.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
import sys
from typing import Any, Mapping, Sequence

from neodroid_protocol import ErrorCode
from websockets.asyncio.server import ServerConnection, serve

from .config import MockConfig, config_problems, parse_config
from .manifest import manifest_dict
from .session import Session, send_error

PING_INTERVAL_S = 1.0
PING_TIMEOUT_S = 3.0


class MockStation:
    """Single-session ownership: one client at a time, no hardware to release."""

    def __init__(self, config: MockConfig, manifest: Mapping[str, Any]) -> None:
        self._config = config
        self._manifest = manifest
        self._busy = False

    async def handler(self, websocket: ServerConnection) -> None:
        if self._busy:
            await send_error(websocket, ErrorCode.SESSION_BUSY, "another client owns the station")
            return
        self._busy = True
        try:
            await Session(self._config, self._manifest).run(websocket)
        finally:
            self._busy = False


async def serve_station(config: MockConfig, manifest: Mapping[str, Any]) -> None:
    """Serve until SIGINT or SIGTERM; the single composition root for the mock."""
    station = MockStation(config, manifest)
    stop = asyncio.Event()
    _install_signal_handlers(asyncio.get_running_loop(), stop)
    async with serve(
        station.handler,
        config.host,
        config.port,
        ping_interval=PING_INTERVAL_S,
        ping_timeout=PING_TIMEOUT_S,
    ):
        await stop.wait()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the mock station; return a process exit code."""
    config = parse_config(argv)
    problems = config_problems(config)
    if problems:
        for problem in problems:
            _log(problem)
        return 2
    try:
        manifest = manifest_dict(config)
    except ValueError as exc:
        _log(f"invalid manifest: {exc}")
        return 1
    _log(f"starting on ws://{config.host}:{config.port} at {config.rate_hz:g} Hz")
    try:
        asyncio.run(serve_station(config, manifest))
    except OSError as exc:
        _log(f"cannot serve on {config.host}:{config.port}: {exc}")
        return 1
    _log("stopped")
    return 0


def _install_signal_handlers(loop: asyncio.AbstractEventLoop, stop: asyncio.Event) -> None:
    for signum in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(signum, stop.set)


def _log(message: str) -> None:
    print(f"artoo-mock: {message}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
