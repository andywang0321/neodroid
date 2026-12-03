"""Build the contract §5 manifest from the station configuration.

The manifest is validated with the protocol package before the station serves
it; an invalid manifest is a station bug and therefore raises.
"""

from __future__ import annotations

from typing import Any

from neodroid_protocol.manifest import manifest_to_dict, validate_manifest
from neodroid_protocol.types import API_VERSION, CameraSpec, Manifest, ValueSpec

from . import __version__
from .config import MockConfig
from .sim import ACTION_SIZE, CAMERA_KEYS

STATION = "mock"
STATION_CONFIG = "mock-v0"
CAPABILITIES = ("reset", "step", "spec")

ACTION_NAMES = (
    "joint_velocity_1",
    "joint_velocity_2",
    "joint_velocity_3",
    "joint_velocity_4",
    "joint_velocity_5",
    "joint_velocity_6",
    "joint_velocity_7",
    "gripper_position",
)

OBSERVATIONS = {
    "observation/joint_position": ValueSpec(shape=(7,), dtype="float32"),
    "observation/joint_velocity": ValueSpec(shape=(7,), dtype="float32"),
    "observation/gripper_position": ValueSpec(shape=(1,), dtype="float32"),
}

DIAGNOSTICS = {
    "neodroid/tick": ValueSpec(shape=(), dtype="int64"),
    "neodroid/t_capture_ns": ValueSpec(shape=(), dtype="int64"),
    "neodroid/dt_ns": ValueSpec(shape=(), dtype="int64"),
    "neodroid/request_seq": ValueSpec(shape=(), dtype="int64"),
    "neodroid/prev_action_seq": ValueSpec(shape=(), dtype="int64"),
    "neodroid/prev_action_t_apply_ns": ValueSpec(shape=(), dtype="int64"),
}


def build_manifest(config: MockConfig) -> Manifest:
    """The manifest for ``config``, guaranteed to pass ``validate_manifest``."""
    manifest = Manifest(
        station=STATION,
        api_version=API_VERSION,
        rate_hz=config.rate_hz,
        capabilities=CAPABILITIES,
        action=ValueSpec(shape=(ACTION_SIZE,), dtype="float32"),
        action_names=ACTION_NAMES,
        observations=dict(OBSERVATIONS),
        diagnostics=dict(DIAGNOSTICS),
        cameras={key: CameraSpec(width=config.image_width, height=config.image_height) for key in CAMERA_KEYS},
        build={"artoo": __version__, "protocol": API_VERSION, "station_config": STATION_CONFIG},
    )
    problems = validate_manifest(manifest)
    if problems:
        raise ValueError("invalid mock manifest: " + "; ".join(problems))
    return manifest


def manifest_dict(config: MockConfig) -> dict[str, Any]:
    """The wire form of :func:`build_manifest`."""
    return manifest_to_dict(build_manifest(config))
