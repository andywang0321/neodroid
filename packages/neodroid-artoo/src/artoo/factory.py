"""Build the concrete hardware ports the station configuration selects.

Backend modules are imported lazily: the dev machine and CI never import
``franky`` or ``pyzed``, and a missing backend module is a problem value with a
clear message instead of an ``ImportError`` traceback. The module and class
names here are the integration contract with the W1/W2 backends:

- ``fake`` robot -> ``artoo.hardware.fake_arm.FakeArm()``
- ``franky`` robot -> ``artoo.hardware.franky_arm.FrankyArm(ip=...)``
- ``fake`` camera -> ``artoo.cameras.fake.FakeCamera(width=..., height=..., record_width=..., record_height=...)``
- ``zed`` camera -> ``artoo.cameras.zed.ZedCamera(serial=..., width=..., height=...,
  record_width=..., record_height=...)``
- ``null`` gripper -> ``artoo.hardware.null_gripper.NullGripper()``
- ``robotiq`` gripper -> ``artoo.hardware.robotiq_gripper.RobotiqGripper(device_id=..., ...)``
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .config import CameraConfig, GripperConfig, RobotConfig, StationConfig
from .hardware.contract import ArmPort, CameraPort, GripperPort, HardwareFault

ROBOT_BACKENDS: Mapping[str, tuple[str, str]] = {
    "fake": ("artoo.hardware.fake_arm", "FakeArm"),
    "franky": ("artoo.hardware.franky_arm", "FrankyArm"),
}
CAMERA_BACKENDS: Mapping[str, tuple[str, str]] = {
    "fake": ("artoo.cameras.fake", "FakeCamera"),
    "zed": ("artoo.cameras.zed", "ZedCamera"),
}
GRIPPER_BACKENDS: Mapping[str, tuple[str, str]] = {
    "null": ("artoo.hardware.null_gripper", "NullGripper"),
    "robotiq": ("artoo.hardware.robotiq_gripper", "RobotiqGripper"),
}


@dataclass(frozen=True)
class StationPorts:
    """The concrete hardware boundary the shared session drives."""

    arm: ArmPort
    cameras: Mapping[str, CameraPort]
    gripper: GripperPort


@dataclass(frozen=True)
class PortsResult:
    """The outcome of :func:`build_ports`: the ports and/or their problems."""

    ports: StationPorts | None = None
    problems: tuple[str, ...] = ()


def build_ports(config: StationConfig) -> PortsResult:
    """Build every port ``config`` selects; backend problems are values."""
    problems: list[str] = []
    arm = _build_arm(config.robot, problems)
    cameras = _build_cameras(config.cameras, problems)
    gripper = _build_gripper(config.gripper, problems)
    if arm is None or gripper is None or problems:
        return PortsResult(problems=tuple(dict.fromkeys(problems)))
    return PortsResult(ports=StationPorts(arm=arm, cameras=cameras, gripper=gripper))


def connect_ports(ports: StationPorts) -> list[str]:
    """Connect every port; return the problems (empty means the station is ready)."""
    problems = _fault_problems("arm", ports.arm.connect())
    for key, camera in ports.cameras.items():
        problems += _fault_problems(f"camera {key}", camera.open())
    problems += _fault_problems("gripper", ports.gripper.connect())
    return problems


def close_ports(ports: StationPorts) -> None:
    """Release every port; safe after a failed connect."""
    ports.arm.close()
    for camera in ports.cameras.values():
        camera.close()
    ports.gripper.close()


def _build_arm(robot: RobotConfig, problems: list[str]) -> ArmPort | None:
    target = ROBOT_BACKENDS.get(robot.backend)
    if target is None:
        problems.append(f"unknown robot backend {robot.backend!r}; expected one of {sorted(ROBOT_BACKENDS)}")
        return None
    kwargs: dict[str, Any] = {} if robot.backend == "fake" else {"ip": robot.ip}
    return _instantiate(target, f"robot backend {robot.backend!r}", kwargs, problems)


def _build_cameras(cameras: Mapping[str, CameraConfig], problems: list[str]) -> dict[str, CameraPort]:
    ports: dict[str, CameraPort] = {}
    for key, camera in cameras.items():
        target = CAMERA_BACKENDS.get(camera.backend)
        if target is None:
            problems.append(f"unknown camera backend {camera.backend!r} for {key!r}")
            continue
        record = {"record_width": camera.record_width, "record_height": camera.record_height}
        size = {"width": camera.width, "height": camera.height}
        kwargs = {**size, **record} if camera.backend == "fake" else {"serial": camera.serial, **size, **record}
        port = _instantiate(target, f"camera backend {camera.backend!r} for {key!r}", kwargs, problems)
        if port is not None:
            ports[key] = port
    return ports


def _build_gripper(gripper: GripperConfig, problems: list[str]) -> GripperPort | None:
    target = GRIPPER_BACKENDS.get(gripper.backend)
    if target is None:
        problems.append(f"unknown gripper backend {gripper.backend!r}; expected one of {sorted(GRIPPER_BACKENDS)}")
        return None
    kwargs: dict[str, Any] = (
        {}
        if gripper.backend == "null"
        else {
            "device_id": gripper.device_id,
            "com_port": gripper.com_port,
            "speed": gripper.speed,
            "force": gripper.force,
        }
    )
    return _instantiate(target, f"gripper backend {gripper.backend!r}", kwargs, problems)


def _instantiate(
    target: tuple[str, str],
    label: str,
    kwargs: Mapping[str, Any],
    problems: list[str],
) -> Any:
    module_name, class_name = target
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        problems.append(f"{label} is unavailable: {exc}")
        return None
    factory = getattr(module, class_name, None)
    if factory is None:
        problems.append(f"backend module {module_name!r} does not define {class_name}")
        return None
    try:
        return factory(**dict(kwargs))
    except (TypeError, ValueError) as exc:
        problems.append(f"cannot construct {label}: {exc}")
        return None


def _fault_problems(label: str, fault: HardwareFault | None) -> list[str]:
    return [] if fault is None else [f"{label}: {fault.kind}: {fault.message}"]
