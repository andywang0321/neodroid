"""Station configuration and its validation.

:class:`MockConfig` is the M0 mock-station option set (``artoo-mock`` parses its
flags); :class:`StationConfig` is the M1 station loaded from ``artoo.toml`` with
the standard-library ``tomllib`` (schema in ``docs/m1.md``). A bad configuration
is a value -- :func:`config_problems`, :func:`station_config_problems`, or the
problems in :class:`ConfigLoad` -- never an exception.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import Field, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeGuard

import tomllib
from neodroid_protocol.types import (
    DEFAULT_ACTION_TIMEOUT_S,
    DEFAULT_PORT,
    DEFAULT_RATE_HZ,
)

from . import droid

MIN_PORT = 1
MAX_PORT = 65535
DEFAULT_IMAGE_WIDTH = 320
DEFAULT_IMAGE_HEIGHT = 180

DEFAULT_ROBOT_IP = "172.16.0.2"
DEFAULT_PAYLOAD_MASS_KG = 1.1
DEFAULT_PAYLOAD_COM_M = (0.0, 0.0, 0.057)
ROBOT_BACKENDS = ("fake", "franky")
CAMERA_BACKENDS = ("fake", "zed")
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
    if not _is_int(config.port) or not MIN_PORT <= config.port <= MAX_PORT:
        problems.append(f"port must be an integer in {MIN_PORT}..{MAX_PORT}, got {config.port!r}")
    if not _is_positive_finite(config.rate_hz):
        problems.append(f"rate_hz must be finite and positive, got {config.rate_hz!r}")
    if not _is_int(config.image_width) or config.image_width <= 0:
        problems.append(f"image_width must be a positive integer, got {config.image_width!r}")
    if not _is_int(config.image_height) or config.image_height <= 0:
        problems.append(f"image_height must be a positive integer, got {config.image_height!r}")
    if not _is_positive_finite(config.action_timeout_s):
        problems.append(f"action_timeout_s must be finite and positive, got {config.action_timeout_s!r}")
    return problems


@dataclass(frozen=True)
class ServerConfig:
    """``[server]``: where to serve and at what cadence."""

    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    rate_hz: float = DEFAULT_RATE_HZ
    action_timeout_s: float = DEFAULT_ACTION_TIMEOUT_S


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


def default_cameras() -> dict[str, CameraConfig]:
    """The two DROID policy cameras, on ZED by default."""
    return {key: CameraConfig() for key in POLICY_CAMERA_KEYS}


@dataclass(frozen=True)
class StationConfig:
    """The M1 station configuration; see ``docs/m1.md`` for the TOML schema."""

    server: ServerConfig = field(default_factory=ServerConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    cameras: Mapping[str, CameraConfig] = field(default_factory=default_cameras)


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
    server = _section(ServerConfig, raw.get("server"), "server", problems)
    robot = _section(RobotConfig, raw.get("robot"), "robot", problems)
    cameras = _parse_cameras(raw.get("cameras"), problems)
    problems += [f"unknown top-level key {key!r}" for key in sorted(set(raw) - {"server", "robot", "cameras"})]
    config = StationConfig(server=server, robot=robot, cameras=cameras)
    problems += station_config_problems(config)
    return config, problems


def station_config_problems(config: StationConfig) -> list[str]:
    """Return every reason the station ``config`` cannot serve; empty means valid."""
    if not isinstance(config, StationConfig):
        return ["config must be a StationConfig"]
    return _server_problems(config.server) + _robot_problems(config.robot) + _camera_problems(config.cameras)


def _server_problems(server: object) -> list[str]:
    if not isinstance(server, ServerConfig):
        return ["server must be a [server] table"]
    problems: list[str] = []
    if not isinstance(server.host, str) or not server.host:
        problems.append("server.host must be a non-empty string")
    if not _is_int(server.port) or not MIN_PORT <= server.port <= MAX_PORT:
        problems.append(f"server.port must be an integer in {MIN_PORT}..{MAX_PORT}, got {server.port!r}")
    if not _is_positive_finite(server.rate_hz):
        problems.append(f"server.rate_hz must be finite and positive, got {server.rate_hz!r}")
    if not _is_positive_finite(server.action_timeout_s):
        problems.append(f"server.action_timeout_s must be finite and positive, got {server.action_timeout_s!r}")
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
    if not _is_positive_finite(robot.reset_relative_dynamics) or robot.reset_relative_dynamics > 1.0:
        problems.append("robot.reset_relative_dynamics must be finite and in (0, 1]")
    if not (_is_finite_number(robot.payload_mass_kg) and robot.payload_mass_kg >= 0):
        problems.append("robot.payload_mass_kg must be finite and non-negative")
    if len(robot.payload_com_m) != 3 or not all(_is_finite_number(value) for value in robot.payload_com_m):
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
        if not _is_int(camera.serial) or camera.serial < 0:
            problems.append(f"cameras.{key}.serial must be a non-negative integer, got {camera.serial!r}")
        for name in ("width", "height"):
            value = getattr(camera, name)
            if not _is_int(value) or value <= 0:
                problems.append(f"cameras.{key}.{name} must be a positive integer, got {value!r}")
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
        cameras[key] = _section(CameraConfig, entry, f"cameras.{key}", problems)
    return cameras


def _section(cls: type[Any], table: object, label: str, problems: list[str]) -> Any:
    """Build one config dataclass from an optional TOML table, collecting problems."""
    if table is None:
        return cls()
    if not isinstance(table, Mapping):
        problems.append(f"{label} must be a TOML table")
        return cls()
    names = {section_field.name for section_field in fields(cls)}
    values: dict[str, Any] = {}
    for section_field in fields(cls):
        if section_field.name not in table:
            continue
        value, problem = _coerce(section_field, table[section_field.name], f"{label}.{section_field.name}")
        if problem is not None:
            problems.append(problem)
        else:
            values[section_field.name] = value
    problems.extend(f"unknown key {label}.{key}" for key in sorted(set(table) - names))
    return cls(**values)


def _coerce(section_field: Field[Any], value: object, where: str) -> tuple[Any, str | None]:
    """Check one TOML value against the dataclass field default's type."""
    default = section_field.default
    if isinstance(default, bool):
        return (value, None) if isinstance(value, bool) else (None, f"{where} must be a boolean")
    if isinstance(default, int):
        return (value, None) if _is_int(value) else (None, f"{where} must be an integer")
    if isinstance(default, float):
        return (float(value), None) if _is_finite_number(value) else (None, f"{where} must be a finite number")
    if isinstance(default, str):
        return (value, None) if isinstance(value, str) else (None, f"{where} must be a string")
    if isinstance(default, tuple):
        return _float_tuple(value, len(default), where)
    return value, None


def _float_tuple(value: object, size: int, where: str) -> tuple[Any, str | None]:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        return None, f"{where} must be {size} finite numbers"
    items: list[float] = []
    for item in value:
        if not _is_finite_number(item):
            return None, f"{where} must be {size} finite numbers"
        items.append(float(item))
    return tuple(items), None


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_positive_finite(value: object) -> bool:
    return _is_finite_number(value) and value > 0
