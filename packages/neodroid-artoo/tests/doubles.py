"""Local doubles for the W3 tests: frozen protocols only, no W1/W2 modules.

The hardware station and the shared session are exercised against these, so the
W3 tests stay independent of the fake/franky arm and fake/ZED camera files that
land in parallel work packages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from artoo import droid
from artoo.config import POLICY_CAMERA_KEYS, CameraConfig, GripperConfig, RobotConfig, ServerConfig, StationConfig
from artoo.datasets_config import DatasetsConfig
from artoo.factory import StationPorts
from artoo.hardware.contract import (
    ArmState,
    CameraFrame,
    CollisionThresholds,
    HardwareFault,
    ImpedanceGains,
)

DOF = droid.DOF
FAST_RATE_HZ = 100.0
FAST_TIMEOUT_S = 1.0


class LocalArm:
    """An ``ArmPort`` double that records calls and hands out scripted state."""

    def __init__(self, q: np.ndarray | None = None, error_code: int = 0) -> None:
        self.q = np.asarray(droid.RESET_JOINTS if q is None else q, dtype=np.float64).copy()
        self.dq = np.zeros(DOF, dtype=np.float64)
        self.error_code = error_code
        self.error_message: str | None = "arm error" if error_code else None
        self.targets: list[np.ndarray] = []
        self.moves: list[tuple[np.ndarray, float]] = []
        self.calls: list[str] = []
        self.faults: dict[str, HardwareFault] = {}
        self.collision: CollisionThresholds | None = None
        self.gains: ImpedanceGains | None = None
        self.connected = False
        self.impedance = False
        self.closed = False
        self.track_gain = 0.35
        self._target: np.ndarray | None = None

    def connect(self) -> HardwareFault | None:
        self.calls.append("connect")
        self.connected = self._fault("connect") is None
        return self._fault("connect")

    def close(self) -> None:
        self.calls.append("close")
        self.connected = False
        self.closed = True

    def read(self) -> ArmState | HardwareFault:
        self.calls.append("read")
        fault = self._fault("read")
        if fault is not None:
            return fault
        if self._target is not None:
            self.q = self.q + self.track_gain * (self._target - self.q)
        return ArmState(q=self.q.copy(), dq=self.dq.copy(), t_state_ns=1, error_code=self.error_code)

    def recover(self) -> HardwareFault | None:
        self.calls.append("recover")
        self._target = None
        return self._fault("recover")

    def set_collision_behavior(self, thresholds: CollisionThresholds) -> HardwareFault | None:
        self.calls.append("set_collision_behavior")
        self.collision = thresholds
        return self._fault("set_collision_behavior")

    def move_to(self, q: np.ndarray, relative_dynamics: float) -> HardwareFault | None:
        self.calls.append("move_to")
        self.q = np.asarray(q, dtype=np.float64).copy()
        self.moves.append((self.q.copy(), relative_dynamics))
        return self._fault("move_to")

    def start_impedance(self, gains: ImpedanceGains) -> HardwareFault | None:
        self.calls.append("start_impedance")
        self.gains = gains
        self.impedance = True
        return self._fault("start_impedance")

    def set_target(self, q_d: np.ndarray) -> HardwareFault | None:
        self.calls.append("set_target")
        self._target = np.asarray(q_d, dtype=np.float64).copy()
        self.targets.append(self._target.copy())
        return self._fault("set_target")

    def stop_impedance(self) -> HardwareFault | None:
        self.calls.append("stop_impedance")
        self.impedance = False
        return self._fault("stop_impedance")

    def _fault(self, name: str) -> HardwareFault | None:
        return self.faults.get(name)


class LocalCamera:
    """A ``CameraPort`` double with deterministic RGB8 frames and scripted faults."""

    def __init__(self, width: int = 320, height: int = 180) -> None:
        self.width = width
        self.height = height
        self.opened = False
        self.closed = False
        self.paused = False
        self.reads = 0
        self.faults: dict[str, HardwareFault] = {}
        self.frame_shape: tuple[int, ...] | None = None

    def open(self) -> HardwareFault | None:
        self.opened = self._fault("open") is None
        return self._fault("open")

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def read(self) -> CameraFrame | HardwareFault:
        if not self.opened:
            return HardwareFault("camera", "camera is not open")
        self.reads += 1
        fault = self._fault("read")
        if fault is not None:
            return fault
        shape = self.frame_shape or (self.height, self.width, 3)
        return CameraFrame(rgb=np.full(shape, self.reads % 255, dtype=np.uint8), t_capture_ns=self.reads)

    def close(self) -> None:
        self.closed = True

    def _fault(self, name: str) -> HardwareFault | None:
        return self.faults.get(name)


class LocalGripper:
    """A ``GripperPort`` double that echoes the last commanded opening."""

    def __init__(self) -> None:
        self.position = 0.0
        self.commands: list[float] = []
        self.connected = False
        self.closed = False
        self.faults: dict[str, HardwareFault] = {}

    def connect(self) -> HardwareFault | None:
        self.connected = self._fault("connect") is None
        return self._fault("connect")

    def read(self) -> float | HardwareFault:
        fault = self._fault("read")
        return fault if fault is not None else float(self.position)

    def command(self, position: float) -> HardwareFault | None:
        fault = self._fault("command")
        if fault is None:
            self.commands.append(float(position))
            self.position = float(position)
        return fault

    def close(self) -> None:
        self.closed = True

    def _fault(self, name: str) -> HardwareFault | None:
        return self.faults.get(name)


@dataclass
class LocalPorts:
    """One arm, one camera per policy key, and one gripper."""

    arm: LocalArm
    cameras: dict[str, LocalCamera]
    gripper: LocalGripper

    def as_station_ports(self) -> StationPorts:
        return StationPorts(arm=self.arm, cameras=dict(self.cameras), gripper=self.gripper)


def local_ports(width: int = 320, height: int = 180, error_code: int = 0) -> LocalPorts:
    """A connected set of doubles covering both policy camera keys."""
    return LocalPorts(
        arm=LocalArm(error_code=error_code),
        cameras={key: LocalCamera(width, height) for key in POLICY_CAMERA_KEYS},
        gripper=LocalGripper(),
    )


def fake_cameras(width: int = 320, height: int = 180) -> dict[str, CameraConfig]:
    """Two fake-backend camera entries for the policy keys."""
    return {key: CameraConfig(backend="fake", width=width, height=height) for key in POLICY_CAMERA_KEYS}


def station_config(
    host: str = "127.0.0.1",
    port: int = 9090,
    rate_hz: float = FAST_RATE_HZ,
    action_timeout_s: float = FAST_TIMEOUT_S,
    robot: RobotConfig | None = None,
    cameras: dict[str, CameraConfig] | None = None,
    gripper: GripperConfig | None = None,
    datasets: DatasetsConfig | None = None,
) -> StationConfig:
    """A valid dev-machine :class:`StationConfig` (fake backends); no dataset service by default."""
    values: dict[str, Any] = {
        "server": ServerConfig(host=host, port=port, rate_hz=rate_hz, action_timeout_s=action_timeout_s),
        "robot": robot if robot is not None else RobotConfig(backend="fake"),
        "cameras": cameras if cameras is not None else fake_cameras(),
        "gripper": gripper if gripper is not None else GripperConfig(),
        "datasets": datasets if datasets is not None else DatasetsConfig(port=0),
    }
    return StationConfig(**values)
