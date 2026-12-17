"""The ``artoo`` console entry point: the composition root for the real station.

``main`` loads ``artoo.toml`` (standard-library ``tomllib``), starts the
WebSocket listener immediately, then lets :mod:`artoo.lifecycle` warm the
hardware in the background. Hardware failures are retryable state, not process
exits. Protocol data never reaches stdout; diagnostics go to stderr.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import signal
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from websockets.asyncio.server import serve as serve_websocket

from .config import StationConfig, load_config, station_config_problems
from .factory import StationPorts
from .lifecycle import LifecycleBackend, LifecycleManager, loop_clock, loop_sleep
from .lifecycle_backend import HardwareBackend, StaticBackend
from .lifecycle_server import LifecycleServer
from .manifest import station_manifest_dict
from .recording.service import DatasetService
from .recording.settings import recorder_factory
from .session_support import SessionTiming
from .station import StationSettings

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
    loaded = _load_station_config(args)
    if not isinstance(loaded, StationConfig):
        _report(loaded)
        return EXIT_CONFIG
    config: StationConfig = loaded
    try:
        manifest = station_manifest_dict(config)
    except ValueError as exc:
        _report((f"invalid station manifest: {exc}",))
        return EXIT_STARTUP
    backend = HardwareBackend(config)
    _log(f"listening on ws://{config.server.host}:{config.server.port} at {config.server.rate_hz:g} Hz")
    try:
        return asyncio.run(serve_lifecycle(config, backend, manifest))
    except OSError as exc:
        _report((f"cannot serve on {config.server.host}:{config.server.port}: {exc}",))
        return EXIT_STARTUP


async def serve_lifecycle(
    config: StationConfig,
    backend: LifecycleBackend,
    manifest: Mapping[str, Any],
    stop: asyncio.Event | None = None,
) -> int:
    """Listen first, then warm the hardware; serve until ``stop`` or SIGINT/SIGTERM."""
    manager = LifecycleManager(backend, config.lifecycle, loop_clock(), loop_sleep)
    server = LifecycleServer(manager, manifest, session_timing(config), recorder_factory(config, manifest))
    service = _dataset_service(config)
    event = _stop_event(stop)
    try:
        if service is not None and not _start_dataset_service(service, config):
            return EXIT_STARTUP
        async with serve_websocket(
            server.handler,
            config.server.host,
            config.server.port,
            ping_interval=PING_INTERVAL_S,
            ping_timeout=PING_TIMEOUT_S,
        ):
            await manager.start()
            await event.wait()
    finally:
        await manager.shutdown()
        if service is not None:
            service.stop()
    _log("stopped")
    return 0


async def serve_station(
    config: StationConfig,
    ports: StationPorts,
    manifest: Mapping[str, Any],
    stop: asyncio.Event | None = None,
) -> int:
    """Serve an already-connected station (the M0/M1 in-process test path)."""
    backend = StaticBackend(ports, station_settings(config))
    return await serve_lifecycle(config, backend, manifest, stop)


def station_settings(config: StationConfig) -> StationSettings:
    """The hardware-station settings implied by ``config``."""
    return StationSettings(
        reset_on_start=config.robot.reset_on_start,
        reset_relative_dynamics=config.robot.reset_relative_dynamics,
        camera_sizes={key: (camera.width, camera.height) for key, camera in config.cameras.items()},
        record_sizes={key: (camera.record_width, camera.record_height) for key, camera in config.cameras.items()},
        reset_joints=config.robot.reset_joints,
        park_joints=config.lifecycle.park_joints,
    )


def session_timing(config: StationConfig) -> SessionTiming:
    """The cadence the station serves, from the ``[server]`` section."""
    return SessionTiming(
        rate_hz=config.server.rate_hz,
        action_timeout_s=config.server.action_timeout_s,
        cadence=config.server.cadence,
    )


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="artoo", description="neodroid real station")
    parser.add_argument("--config", required=True, help="path to artoo.toml")
    parser.add_argument(
        "--reset-joints",
        default=None,
        help="JSON 7-array overriding the position-mode reset pose (M2 A/B start-pose alignment)",
    )
    return parser.parse_args(argv)


def _load_station_config(args: argparse.Namespace) -> StationConfig | list[str]:
    """Load and validate the config, then apply ``--reset-joints``."""
    loaded = load_config(args.config)
    if loaded.config is None or loaded.problems:
        return list(loaded.problems)
    return _apply_reset_override(loaded.config, args)


def _apply_reset_override(config: StationConfig, args: argparse.Namespace) -> StationConfig | list[str]:
    """Apply ``--reset-joints``; a problem list is a configuration error."""
    if args.reset_joints is None:
        return config
    try:
        values = json.loads(args.reset_joints)
    except ValueError as exc:
        return [f"--reset-joints is not valid JSON: {exc}"]
    if not isinstance(values, list):
        return ["--reset-joints must be a JSON array of 7 numbers"]
    candidate = replace(config, robot=replace(config.robot, reset_joints=tuple(values)))
    problems = station_config_problems(candidate)
    return problems if problems else candidate


def install_signal_handlers(loop: asyncio.AbstractEventLoop, stop: asyncio.Event) -> None:
    """Make SIGINT and SIGTERM set ``stop``; platforms without it keep running."""
    for signum in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(signum, stop.set)


def _stop_event(stop: asyncio.Event | None) -> asyncio.Event:
    """The caller's stop event, or a fresh one wired to SIGINT/SIGTERM."""
    event = stop if stop is not None else asyncio.Event()
    if stop is None:
        install_signal_handlers(asyncio.get_running_loop(), event)
    return event


def _dataset_service(config: StationConfig) -> DatasetService | None:
    """The dataset HTTP service when ``datasets.port > 0``; ``0`` disables it."""
    if config.datasets.port <= 0:
        return None
    return DatasetService(config.datasets.root, config.datasets.host, config.datasets.port)


def _start_dataset_service(service: DatasetService, config: StationConfig) -> bool:
    """Start the dataset service; a bind failure is reported and returns False."""
    try:
        service.start()
    except OSError as exc:
        _report((f"cannot serve datasets on {config.datasets.host}:{config.datasets.port}: {exc}",))
        return False
    return True


def _report(problems: Sequence[str]) -> None:
    for problem in problems:
        _log(problem)


def _log(message: str) -> None:
    print(f"artoo: {message}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
