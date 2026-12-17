"""Build the contract §5 manifest from a station configuration.

The manifest is validated with the protocol package before the station serves
it; an invalid manifest is a station bug and therefore raises. The mock and the
real station declare the same policy keys; the action modes, recording
capability and camera sizes come from the configuration.
"""

from __future__ import annotations

from typing import Any

from neodroid_protocol.manifest import manifest_to_dict, validate_manifest
from neodroid_protocol.types import (
    API_VERSION,
    ActionModeSpec,
    CameraSpec,
    Manifest,
    RecordingSpec,
    ValueSpec,
)

from . import __version__, droid
from .config import MockConfig, StationConfig
from .sim import CAMERA_KEYS

RECORDING_FORMATS = ("v2.1", "v3.0")

JOINT_NAMES = tuple(f"joint_velocity_{index}" for index in range(1, 8)) + ("gripper_position",)
CARTESIAN_NAMES = (
    "linear_velocity_x",
    "linear_velocity_y",
    "linear_velocity_z",
    "angular_velocity_x",
    "angular_velocity_y",
    "angular_velocity_z",
    "gripper_position",
)

JOINT_MODE = ActionModeSpec(
    shape=(8,),
    dtype="float32",
    names=JOINT_NAMES,
    frame="joint",
    normalization="max_abs",
    scales=(droid.ACTION_SCALE,) * 7,
)
CARTESIAN_MODE = ActionModeSpec(
    shape=(7,),
    dtype="float32",
    names=CARTESIAN_NAMES,
    frame="base",
    normalization="l2",
    scales=(
        droid.MAX_LIN_DELTA,
        droid.MAX_LIN_DELTA,
        droid.MAX_LIN_DELTA,
        droid.MAX_ROT_DELTA,
        droid.MAX_ROT_DELTA,
        droid.MAX_ROT_DELTA,
    ),
)

OBSERVATIONS = {
    "observation/joint_position": ValueSpec(shape=(7,), dtype="float32"),
    "observation/joint_velocity": ValueSpec(shape=(7,), dtype="float32"),
    "observation/gripper_position": ValueSpec(shape=(1,), dtype="float32"),
    "observation/joint_target": ValueSpec(shape=(7,), dtype="float32"),
}

DIAGNOSTICS = {
    "neodroid/tick": ValueSpec(shape=(), dtype="int64"),
    "neodroid/t_capture_ns": ValueSpec(shape=(), dtype="int64"),
    "neodroid/dt_ns": ValueSpec(shape=(), dtype="int64"),
    "neodroid/request_seq": ValueSpec(shape=(), dtype="int64"),
    "neodroid/prev_action_seq": ValueSpec(shape=(), dtype="int64"),
    "neodroid/prev_action_t_apply_ns": ValueSpec(shape=(), dtype="int64"),
}

MOCK_STATION = "mock"
MOCK_STATION_CONFIG = "mock-v0"
REAL_STATION = "panda"
REAL_STATION_CONFIG = "hardware-v1"


def build_manifest(config: MockConfig) -> Manifest:
    """The manifest for the mock station, guaranteed to pass validation."""
    return _manifest(
        station=MOCK_STATION,
        rate_hz=config.rate_hz,
        cameras={key: (config.image_width, config.image_height) for key in CAMERA_KEYS},
        station_config=MOCK_STATION_CONFIG,
        action_modes={"joint_velocity": JOINT_MODE},
        capabilities=("reset", "step", "spec"),
        recording=RecordingSpec(),
        label="mock",
    )


def build_station_manifest(config: StationConfig) -> Manifest:
    """The manifest for the hardware station, guaranteed to pass validation."""
    modes = {"joint_velocity": JOINT_MODE, "cartesian_velocity": CARTESIAN_MODE}
    capabilities = ("reset", "step", "spec", "record")
    if config.datasets.port > 0:
        capabilities += ("datasets",)
    recording = RecordingSpec(formats=RECORDING_FORMATS, datasets_port=config.datasets.port)
    return _manifest(
        station=REAL_STATION,
        rate_hz=config.server.rate_hz,
        cameras={key: (camera.width, camera.height) for key, camera in config.cameras.items()},
        station_config=REAL_STATION_CONFIG,
        action_modes=modes,
        capabilities=capabilities,
        recording=recording,
        label="station",
    )


def manifest_dict(config: MockConfig) -> dict[str, Any]:
    """The wire form of :func:`build_manifest`."""
    return manifest_to_dict(build_manifest(config))


def station_manifest_dict(config: StationConfig) -> dict[str, Any]:
    """The wire form of :func:`build_station_manifest`."""
    return manifest_to_dict(build_station_manifest(config))


def _manifest(
    station: str,
    rate_hz: float,
    cameras: dict[str, tuple[int, int]],
    station_config: str,
    action_modes: dict[str, ActionModeSpec],
    capabilities: tuple[str, ...],
    recording: RecordingSpec,
    label: str,
) -> Manifest:
    manifest = Manifest(
        station=station,
        api_version=API_VERSION,
        rate_hz=rate_hz,
        capabilities=capabilities,
        action_modes=action_modes,
        observations=dict(OBSERVATIONS),
        diagnostics=dict(DIAGNOSTICS),
        cameras={key: CameraSpec(width=size[0], height=size[1]) for key, size in cameras.items()},
        recording=recording,
        build={"artoo": __version__, "protocol": API_VERSION, "station_config": station_config},
    )
    problems = validate_manifest(manifest)
    if problems:
        raise ValueError(f"invalid {label} manifest: " + "; ".join(problems))
    return manifest
