"""Real hardware backend for the lifecycle manager.

This is the only lifecycle module that imports the factory and the concrete
station. Every method is blocking by design; :mod:`artoo.lifecycle` runs them in
worker threads.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence

from .config import StationConfig
from .factory import StationPorts, build_ports, close_ports, connect_ports
from .hardware.contract import HardwareFault
from .station import HardwareStation, StationSettings


class HardwareBackend:
    """Build, connect, park, and release the hardware selected by ``config``."""

    def __init__(self, config: StationConfig) -> None:
        self._config = config
        self._ports: StationPorts | None = None
        self._station: HardwareStation | None = None
        self._lock = threading.RLock()

    def connect(self) -> Sequence[str]:
        with self._lock:
            if self._station is not None:
                return []
            built = build_ports(self._config)
            if built.ports is None or built.problems:
                return list(built.problems)
            problems = connect_ports(built.ports)
            if problems:
                close_ports(built.ports)
                return problems
            station = HardwareStation(
                built.ports.arm,
                built.ports.cameras,
                built.ports.gripper,
                self._settings(),
            )
            fault = station.hold()
            if fault is not None:
                station.close()
                return [f"{fault.kind}: {fault.message}"]
            self._ports, self._station = built.ports, station
            return []

    def close(self) -> None:
        with self._lock:
            station, ports = self._station, self._ports
            self._station = self._ports = None
            if station is not None:
                station.close()
            elif ports is not None:
                close_ports(ports)

    def station(self) -> HardwareStation:
        if self._station is None:
            raise RuntimeError("the hardware is not connected")
        return self._station

    def park(self) -> Sequence[str]:
        with self._lock:
            if self._station is None:
                return []
            return _fault_problems(self._station.park())

    def pause_cameras(self) -> None:
        with self._lock:
            if self._station is not None:
                self._station.pause_cameras()

    def resume_cameras(self) -> None:
        with self._lock:
            if self._station is not None:
                self._station.resume_cameras()

    def spec(self) -> dict[str, object]:
        with self._lock:
            return dict(self._station.spec()) if self._station is not None else {}

    def _settings(self) -> StationSettings:
        config = self._config
        return StationSettings(
            reset_on_start=config.robot.reset_on_start,
            reset_relative_dynamics=config.robot.reset_relative_dynamics,
            camera_sizes={key: (camera.width, camera.height) for key, camera in config.cameras.items()},
            record_sizes={key: (camera.record_width, camera.record_height) for key, camera in config.cameras.items()},
            reset_joints=config.robot.reset_joints,
            park_joints=config.lifecycle.park_joints,
        )


class StaticBackend:
    """An already-connected station for ``serve_station`` and in-process tests."""

    def __init__(self, ports: StationPorts, settings: StationSettings) -> None:
        self._station = HardwareStation(ports.arm, ports.cameras, ports.gripper, settings)

    def connect(self) -> Sequence[str]:
        return []

    def close(self) -> None:
        self._station.close()

    def station(self) -> HardwareStation:
        return self._station

    def park(self) -> Sequence[str]:
        return _fault_problems(self._station.park())

    def pause_cameras(self) -> None:
        self._station.pause_cameras()

    def resume_cameras(self) -> None:
        self._station.resume_cameras()

    def spec(self) -> dict[str, object]:
        return dict(self._station.spec())


def _fault_problems(fault: HardwareFault | None) -> list[str]:
    return [] if fault is None else [f"{fault.kind}: {fault.message}"]
