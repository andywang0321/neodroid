"""artoo mock station: the asyncio WebSocket server and its command surface.

The listeners serve one session at a time (contract §9); the shared session
module owns the protocol and this module owns ownership, startup and shutdown.
The M0 mock arm and synthetic cameras sit behind the shared ``StationPort``.
Protocol data never reaches stdout: logs go to stderr.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import signal
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from websockets.asyncio.server import ServerConnection, serve

from .config import (
    DEFAULT_ACTION_TIMEOUT_S,
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    DEFAULT_PORT,
    DEFAULT_RATE_HZ,
    MockConfig,
    config_problems,
)
from .manifest import manifest_dict
from .session import Session, SessionTiming
from .sim import MockArm, SyntheticCameras, parse_action
from .single_server import SingleSessionServer

PING_INTERVAL_S = 1.0
PING_TIMEOUT_S = 3.0


class MockStationPort:
    """The M0 mock plant behind the shared ``StationPort`` interface."""

    def __init__(self, image_width: int, image_height: int) -> None:
        self._arm = MockArm()
        self._cameras = SyntheticCameras(image_width, image_height)
        self._tick = 0

    def reset(self) -> None:
        """Return to the DROID pose and restart the frame tick."""
        self._arm.reset()
        self._tick = 0

    def apply(self, action: object, mode: str = "joint_velocity") -> str | None:
        """Apply one joint action; a problem string means ``invalid_action``."""
        if mode != "joint_velocity":
            return f"unsupported action mode {mode!r}"
        parsed, problem = parse_action(action)
        if problem is not None:
            return problem
        if parsed is None:
            self._arm.step_toward_target()
        else:
            self._arm.apply(parsed)
        self._tick += 1
        return None

    def observe(self) -> dict[str, list[float]]:
        """The M0 numeric observation values (contract §5)."""
        return self._arm.observe()

    def images(self) -> dict[str, np.ndarray]:
        """The two synthetic RGB8 streams for the current mock tick."""
        return self._cameras.render(self._tick)

    def spec(self) -> dict[str, int]:
        """Mock-only counters, merged into the spec response."""
        return {"action_normalizations": self._arm.normalizations}


class MockStation:
    """Single-session ownership: one client at a time, no hardware to release."""

    def __init__(self, config: MockConfig, manifest: Mapping[str, Any]) -> None:
        self._config = config
        self._manifest = manifest
        self._server = SingleSessionServer(self._new_session)

    def _new_session(self) -> Session:
        port = MockStationPort(self._config.image_width, self._config.image_height)
        timing = SessionTiming(self._config.rate_hz, self._config.action_timeout_s)
        return Session(port, self._manifest, timing)

    async def handler(self, websocket: ServerConnection) -> None:
        """Serve one connection, never more than one at a time."""
        await self._server.handler(websocket)


async def serve_station(config: MockConfig, manifest: Mapping[str, Any]) -> None:
    """Serve until SIGINT or SIGTERM; the composition root for the mock."""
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


def parse_config(argv: Sequence[str] | None = None) -> MockConfig:
    """Parse the ``python -m artoo.mock`` command line into a configuration."""
    parser = argparse.ArgumentParser(prog="artoo-mock", description="neodroid mock station")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"TCP port (default {DEFAULT_PORT})")
    parser.add_argument("--rate", type=float, default=DEFAULT_RATE_HZ, help="control rate in Hz")
    parser.add_argument("--image-width", type=int, default=DEFAULT_IMAGE_WIDTH, help="camera width in pixels")
    parser.add_argument("--image-height", type=int, default=DEFAULT_IMAGE_HEIGHT, help="camera height in pixels")
    parser.add_argument(
        "--action-timeout",
        type=float,
        default=DEFAULT_ACTION_TIMEOUT_S,
        help="seconds without a request before the session is closed",
    )
    args = parser.parse_args(argv)
    return MockConfig(
        host=args.host,
        port=args.port,
        rate_hz=args.rate,
        image_width=args.image_width,
        image_height=args.image_height,
        action_timeout_s=args.action_timeout,
    )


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
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(signum, stop.set)


def _log(message: str) -> None:
    print(f"artoo-mock: {message}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
