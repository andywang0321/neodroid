"""The ``artoo`` console entry point: the composition root for the real station.

``main`` loads ``artoo.toml`` (standard-library ``tomllib``), builds the selected
hardware ports through :mod:`artoo.factory`, connects them, and serves the
unchanged v1.0 WebSocket contract until SIGINT or SIGTERM. Expected failures
print to stderr and become exit codes; protocol data never reaches stdout.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import signal
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from websockets.asyncio.server import serve

from .config import StationConfig, load_config
from .factory import StationPorts, build_ports, close_ports, connect_ports
from .manifest import station_manifest_dict
from .session import Session, SessionTiming, SingleSessionServer
from .station import HardwareStation, StationSettings

#: The hardware reset moves the arm synchronously inside the session, blocking
#: the event loop for as long as the move takes; a short ping timeout would
#: drop a healthy client mid-reset.
PING_INTERVAL_S = 10.0
PING_TIMEOUT_S = 60.0
EXIT_STARTUP = 1
EXIT_CONFIG = 2


def main(argv: Sequence[str] | None = None) -> int:
    """Run the station from ``--config PATH``; return a process exit code."""
    args = _parse_args(argv)
    loaded = load_config(args.config)
    if loaded.config is None or loaded.problems:
        _report(loaded.problems)
        return EXIT_CONFIG
    config = loaded.config
    try:
        manifest = station_manifest_dict(config)
    except ValueError as exc:
        _report((f"invalid station manifest: {exc}",))
        return EXIT_STARTUP
    built = build_ports(config)
    if built.ports is None or built.problems:
        _report(built.problems)
        return EXIT_STARTUP
    problems = connect_ports(built.ports)
    if problems:
        _report(problems)
        close_ports(built.ports)
        return EXIT_STARTUP
    _log(f"serving on ws://{config.server.host}:{config.server.port} at {config.server.rate_hz:g} Hz")
    try:
        return asyncio.run(serve_station(config, built.ports, manifest))
    except OSError as exc:
        _report((f"cannot serve on {config.server.host}:{config.server.port}: {exc}",))
        return EXIT_STARTUP


async def serve_station(
    config: StationConfig,
    ports: StationPorts,
    manifest: Mapping[str, Any],
    stop: asyncio.Event | None = None,
) -> int:
    """Serve the contract until ``stop`` is set, then shut the hardware down."""
    station = HardwareStation(ports.arm, ports.cameras, ports.gripper, station_settings(config))
    server = SingleSessionServer(lambda: Session(station, manifest, session_timing(config)))
    event = stop if stop is not None else asyncio.Event()
    if stop is None:
        install_signal_handlers(asyncio.get_running_loop(), event)
    try:
        async with serve(
            server.handler,
            config.server.host,
            config.server.port,
            ping_interval=PING_INTERVAL_S,
            ping_timeout=PING_TIMEOUT_S,
        ):
            await event.wait()
    finally:
        station.close()
    _log("stopped")
    return 0


def station_settings(config: StationConfig) -> StationSettings:
    """The hardware-station settings implied by ``config``."""
    return StationSettings(
        reset_on_start=config.robot.reset_on_start,
        reset_relative_dynamics=config.robot.reset_relative_dynamics,
        camera_sizes={key: (camera.width, camera.height) for key, camera in config.cameras.items()},
    )


def session_timing(config: StationConfig) -> SessionTiming:
    """The cadence the station serves, from the ``[server]`` section."""
    return SessionTiming(rate_hz=config.server.rate_hz, action_timeout_s=config.server.action_timeout_s)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="artoo", description="neodroid real station")
    parser.add_argument("--config", required=True, help="path to artoo.toml")
    return parser.parse_args(argv)


def install_signal_handlers(loop: asyncio.AbstractEventLoop, stop: asyncio.Event) -> None:
    """Make SIGINT and SIGTERM set ``stop``; platforms without it keep running."""
    for signum in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(signum, stop.set)


def _report(problems: Sequence[str]) -> None:
    for problem in problems:
        _log(problem)


def _log(message: str) -> None:
    print(f"artoo: {message}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
