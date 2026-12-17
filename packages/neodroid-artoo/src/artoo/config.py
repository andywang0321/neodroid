"""Station configuration and its validation.

:class:`MockConfig` is the mock-station option set (``artoo-mock`` parses its
flags); :class:`StationConfig` is the station loaded from ``artoo.toml`` with
the standard-library ``tomllib`` (schema in ``docs/hardware-deploy.md``). A bad configuration
is a value -- :func:`config_problems`, :func:`station_config_problems`, or the
problems in :class:`ConfigLoad` -- never an exception.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomllib
from neodroid_protocol.types import (
    DEFAULT_ACTION_TIMEOUT_S,
    DEFAULT_PORT,
    DEFAULT_RATE_HZ,
)

from . import droid
from .cadence import CADENCE_CLOCK, CADENCES
from .config_toml import is_finite_number, is_int, is_positive_finite, read_section
from .datasets_config import DEFAULT_RECORD_HEIGHT, DEFAULT_RECORD_WIDTH, DatasetsConfig, datasets_problems
from .lifecycle_config import LifecycleConfig, lifecycle_problems, parse_lifecycle

MIN_PORT = 1
MAX_PORT = 65535
DEFAULT_IMAGE_WIDTH = 320
DEFAULT_IMAGE_HEIGHT = 180

DEFAULT_ROBOT_IP = "172.16.0.2"
DEFAULT_PAYLOAD_MASS_KG = 1.1
DEFAULT_PAYLOAD_COM_M = (0.0, 0.0, 0.057)
ROBOT_BACKENDS = ("fake", "franky")
CAMERA_BACKENDS = ("fake", "zed")
GRIPPER_BACKENDS = ("null", "robotiq")
MIN_DEVICE_ID = 1
MAX_DEVICE_ID = 247
MAX_GRIPPER_REGISTER = 255
#: The DROID policy keys; the manifest declares exactly the configured cameras.
POLICY_CAMERA_KEYS = (
    "observation/wrist_image_left",
    "observation/exterior_image_1_left",
)


@dataclass(frozen=True)
class MockConfig:
    """Every knob the mock station exposes."""

    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    rate_hz: float = DEFAULT_RATE_HZ
    image_width: int = DEFAULT_IMAGE_WIDTH
    image_height: int = DEFAULT_IMAGE_HEIGHT
    action_timeout_s: float = DEFAULT_ACTION_TIMEOUT_S


def config_problems(config: MockConfig) -> list[str]:
    """Return every reason ``config`` cannot serve; an empty list means valid."""
    problems: list[str] = []
    if not isinstance(config.host, str) or not config.host:
        problems.append("host must be a non-empty string")
    if not is_int(config.port) or not MIN_PORT <= config.port <= MAX_PORT:
        problems.append(f"port must be an integer in {MIN_PORT}..{MAX_PORT}, got {config.port!r}")
    if not is_positive_finite(config.rate_hz):
        problems.append(f"rate_hz must be finite and positive, got {config.rate_hz!r}")
    if not is_int(config.image_width) or config.image_width <= 0:
        problems.append(f"image_width must be a positive integer, got {config.image_width!r}")
    if not is_int(config.image_height) or config.image_height <= 0:
        problems.append(f"image_height must be a positive integer, got {config.image_height!r}")
    if not is_positive_finite(config.action_timeout_s):
        problems.append(f"action_timeout_s must be finite and positive, got {config.action_timeout_s!r}")
    return problems


@dataclass(frozen=True)
class ServerConfig:
    """``[server]``: where to serve and at what cadence."""

    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    rate_hz: float = DEFAULT_RATE_HZ
    action_timeout_s: float = DEFAULT_ACTION_TIMEOUT_S
    #: ``"clock"`` is the fixed grid (default); ``"client"`` lets the client own the period.
    cadence: str = CADENCE_CLOCK


@dataclass(frozen=True)
class RobotConfig:
    """``[robot]``: the arm backend and the DROID facts recorded for provenance."""

    backend: str = "franky"
    ip: str = DEFAULT_ROBOT_IP
    reset_on_start: bool = True
    reset_relative_dynamics: float = 0.1
    payload_mass_kg: float = DEFAULT_PAYLOAD_MASS_KG
    payload_com_m: tuple[float, float, float] = DEFAULT_PAYLOAD_COM_M
    #: Optional position-mode reset pose (7 joint values); defaults to DROID's.
    reset_joints: tuple[float, ...] | None = None


@dataclass(frozen=True)
class CameraConfig:
    """One ``[cameras.<policy key>]`` entry."""

    backend: str = "zed"
    serial: int = 0
    width: int = DEFAULT_IMAGE_WIDTH
    height: int = DEFAULT_IMAGE_HEIGHT
    record_width: int = DEFAULT_RECORD_WIDTH
    record_height: int = DEFAULT_RECORD_HEIGHT


def default_cameras() -> dict[str, CameraConfig]:
    """The two DROID policy cameras, on ZED by default."""
    return {key: CameraConfig() for key in POLICY_CAMERA_KEYS}


@dataclass(frozen=True)
class GripperConfig:
    """``[gripper]``: the gripper backend and its Modbus settings (0 = open)."""

    backend: str = "null"
    device_id: int = 9
    com_port: str | None = None
    speed: int = 150
    force: int = 100


@dataclass(frozen=True)
class StationConfig:
    """The station configuration; see ``docs/hardware-deploy.md`` for the TOML schema."""

    server: ServerConfig = field(default_factory=ServerConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)
    cameras: Mapping[str, CameraConfig] = field(default_factory=default_cameras)
    gripper: GripperConfig = field(default_factory=GripperConfig)
    datasets: DatasetsConfig = field(default_factory=DatasetsConfig)


@dataclass(frozen=True)
class ConfigLoad:
    """The outcome of :func:`load_config`: the configuration and/or its problems."""

    config: StationConfig | None = None
    problems: tuple[str, ...] = ()


def load_config(path: str | Path) -> ConfigLoad:
    """Read ``artoo.toml``; file, TOML, schema and value problems are values."""
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        return ConfigLoad(problems=(f"cannot read config {path}: {exc}",))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        return ConfigLoad(problems=(f"invalid TOML in {path}: {exc}",))
    config, problems = parse_station_config(raw)
    return ConfigLoad(config=config, problems=tuple(problems))


def parse_station_config(raw: Mapping[str, Any]) -> tuple[StationConfig, list[str]]:
    """Build a :class:`StationConfig` from decoded TOML; problems are values."""
    problems: list[str] = []
    if not isinstance(raw, Mapping):
        return StationConfig(), ["config must be a TOML table"]
    server = read_section(ServerConfig, raw.get("server"), "server", problems)
    robot = read_section(RobotConfig, raw.get("robot"), "robot", problems)
    lifecycle = parse_lifecycle(raw.get("lifecycle"), problems)
    cameras = _parse_cameras(raw.get("cameras"), problems)
    gripper = read_section(GripperConfig, raw.get("gripper"), "gripper", problems)
    datasets = read_section(DatasetsConfig, raw.get("datasets"), "datasets", problems)
    known = {"server", "robot", "lifecycle", "cameras", "gripper", "datasets"}
    problems += [f"unknown top-level key {key!r}" for key in sorted(set(raw) - known)]
    config = StationConfig(
        server=server, robot=robot, lifecycle=lifecycle, cameras=cameras, gripper=gripper, datasets=datasets
    )
    problems += station_config_problems(config)
    return config, problems


def station_config_problems(config: StationConfig) -> list[str]:
    """Return every reason the station ``config`` cannot serve; empty means valid."""
    if not isinstance(config, StationConfig):
        return ["config must be a StationConfig"]
    return (
        _server_problems(config.server)
        + _robot_problems(config.robot)
        + lifecycle_problems(config.lifecycle)
        + _camera_problems(config.cameras)
        + _gripper_problems(config.gripper)
        + datasets_problems(config.datasets)
    )


def _server_problems(server: object) -> list[str]:
    if not isinstance(server, ServerConfig):
        return ["server must be a [server] table"]
    problems: list[str] = []
    if not isinstance(server.host, str) or not server.host:
        problems.append("server.host must be a non-empty string")
    if not is_int(server.port) or not MIN_PORT <= server.port <= MAX_PORT:
        problems.append(f"server.port must be an integer in {MIN_PORT}..{MAX_PORT}, got {server.port!r}")
    if not is_positive_finite(server.rate_hz):
        problems.append(f"server.rate_hz must be finite and positive, got {server.rate_hz!r}")
    if not is_positive_finite(server.action_timeout_s):
        problems.append(f"server.action_timeout_s must be finite and positive, got {server.action_timeout_s!r}")
    if server.cadence not in CADENCES:
        problems.append(f"server.cadence must be one of {list(CADENCES)}, got {server.cadence!r}")
    return problems


def _robot_problems(robot: object) -> list[str]:
    if not isinstance(robot, RobotConfig):
        return ["robot must be a [robot] table"]
    problems: list[str] = []
    if robot.backend not in ROBOT_BACKENDS:
        problems.append(f"robot.backend must be one of {list(ROBOT_BACKENDS)}, got {robot.backend!r}")
    if not isinstance(robot.ip, str) or not robot.ip:
        problems.append("robot.ip must be a non-empty string")
    if not isinstance(robot.reset_on_start, bool):
        problems.append("robot.reset_on_start must be a boolean")
    if not is_positive_finite(robot.reset_relative_dynamics) or robot.reset_relative_dynamics > 1.0:
        problems.append("robot.reset_relative_dynamics must be finite and in (0, 1]")
    if not (is_finite_number(robot.payload_mass_kg) and robot.payload_mass_kg >= 0):
        problems.append("robot.payload_mass_kg must be finite and non-negative")
    if len(robot.payload_com_m) != 3 or not all(is_finite_number(value) for value in robot.payload_com_m):
        problems.append("robot.payload_com_m must be three finite numbers")
    problems += [f"robot.{problem}" for problem in droid.reset_joints_problems(robot.reset_joints)]
    return problems


def _camera_problems(cameras: object) -> list[str]:
    if not isinstance(cameras, Mapping) or not cameras:
        return ["cameras must declare at least one camera"]
    problems: list[str] = []
    for key, camera in cameras.items():
        if not isinstance(key, str) or not key:
            problems.append(f"camera keys must be non-empty strings, got {key!r}")
            continue
        if key not in POLICY_CAMERA_KEYS:
            problems.append(f"camera key {key!r} must be one of {list(POLICY_CAMERA_KEYS)}")
        if not isinstance(camera, CameraConfig):
            problems.append(f"camera {key!r} must be a cameras.{key} table")
            continue
        if camera.backend not in CAMERA_BACKENDS:
            problems.append(f"cameras.{key}.backend must be one of {list(CAMERA_BACKENDS)}, got {camera.backend!r}")
        if not is_int(camera.serial) or camera.serial < 0:
            problems.append(f"cameras.{key}.serial must be a non-negative integer, got {camera.serial!r}")
        for name in ("width", "height", "record_width", "record_height"):
            value = getattr(camera, name)
            if not is_int(value) or value <= 0:
                problems.append(f"cameras.{key}.{name} must be a positive integer, got {value!r}")
    return problems


def _gripper_problems(gripper: object) -> list[str]:
    if not isinstance(gripper, GripperConfig):
        return ["gripper must be a [gripper] table"]
    problems: list[str] = []
    if gripper.backend not in GRIPPER_BACKENDS:
        problems.append(f"gripper.backend must be one of {list(GRIPPER_BACKENDS)}, got {gripper.backend!r}")
    if not is_int(gripper.device_id) or not MIN_DEVICE_ID <= gripper.device_id <= MAX_DEVICE_ID:
        problems.append(
            f"gripper.device_id must be an integer in {MIN_DEVICE_ID}..{MAX_DEVICE_ID}, got {gripper.device_id!r}"
        )
    if gripper.com_port is not None and (not isinstance(gripper.com_port, str) or not gripper.com_port):
        problems.append(f"gripper.com_port must be None or a non-empty string, got {gripper.com_port!r}")
    for name in ("speed", "force"):
        value = getattr(gripper, name)
        if not is_int(value) or not 0 <= value <= MAX_GRIPPER_REGISTER:
            problems.append(f"gripper.{name} must be an integer in 0..{MAX_GRIPPER_REGISTER}, got {value!r}")
    return problems


def _parse_cameras(raw: object, problems: list[str]) -> dict[str, CameraConfig]:
    if raw is None:
        return default_cameras()
    if not isinstance(raw, Mapping):
        problems.append("cameras must be a TOML table")
        return default_cameras()
    cameras: dict[str, CameraConfig] = {}
    for key, entry in raw.items():
        if not isinstance(key, str) or key not in POLICY_CAMERA_KEYS:
            problems.append(f"unknown camera key {key!r}; expected one of {list(POLICY_CAMERA_KEYS)}")
            continue
        cameras[key] = read_section(CameraConfig, entry, f"cameras.{key}", problems)
    return cameras
