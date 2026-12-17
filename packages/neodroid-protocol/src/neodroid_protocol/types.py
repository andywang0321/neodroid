"""Frozen protocol types shared by the station and the client.

These dataclasses are part of the wire contract (``docs/contract.md`` §10).
Implementers may add helpers, but must not change these fields without
reporting the change to the lead.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Tuple

API_VERSION = "2.0"
PROTOCOL_MAJOR = 2

FRAME_MAGIC = 0x4E  # "N"
FRAME_VERSION = 1
ENCODING_RGB8 = 0
FRAME_ENCODINGS = (ENCODING_RGB8,)
FRAME_HEADER_BYTES = 24  # fixed part; key bytes follow, payload is implied

DEFAULT_PORT = 9090
DEFAULT_RATE_HZ = 15.0
DEFAULT_ACTION_TIMEOUT_S = 2.0
DEFAULT_DATASETS_PORT = 9091

DTYPES = ("float32", "float64", "int64", "uint8", "bool")
CAMERA_ENCODINGS = ("rgb8",)
#: The LeRobot dataset formats the recorder can write.
RECORDING_FORMATS = ("v2.1", "v3.0")

#: ``frame`` values an action mode may declare.
ACTION_FRAMES = ("joint", "base")
#: ``normalization`` values an action mode may declare.
ACTION_NORMALIZATIONS = ("max_abs", "l2")


@dataclass(frozen=True)
class ValueSpec:
    """Shape and dtype of one numeric observation or action key."""

    shape: Tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class ActionModeSpec:
    """One action space the station accepts.

    ``names`` labels the components in order (the last one is the gripper
    position). ``scales`` applies to every component except the gripper, in
    order: after normalization the server multiplies by these to get the
    per-tick joint/linear/angular delta.
    """

    shape: Tuple[int, ...]
    dtype: str
    names: Tuple[str, ...]
    frame: str
    normalization: str
    scales: Tuple[float, ...]


@dataclass(frozen=True)
class RecordingSpec:
    """What the station can record and where its dataset service listens."""

    formats: Tuple[str, ...] = ()
    datasets_port: int = 0


@dataclass(frozen=True)
class CameraSpec:
    """One image stream declared by the station."""

    width: int
    height: int
    encoding: str = "rgb8"


@dataclass(frozen=True)
class Manifest:
    """What the station promises the client: modes, keys, shapes, rate, build."""

    station: str
    api_version: str
    rate_hz: float
    capabilities: Tuple[str, ...]
    action_modes: Mapping[str, ActionModeSpec]
    observations: Mapping[str, ValueSpec]
    diagnostics: Mapping[str, ValueSpec]
    cameras: Mapping[str, CameraSpec]
    recording: RecordingSpec
    build: Mapping[str, str]


@dataclass(frozen=True)
class FrameHeader:
    """Header of one binary image frame (layout in contract §2)."""

    key: str
    obs_seq: int
    t_capture_ns: int
    width: int
    height: int
    encoding: int = ENCODING_RGB8


class ErrorCode(str, Enum):
    """Wire error codes; see contract §8."""

    API_VERSION = "api_version"
    SESSION_BUSY = "session_busy"
    PROTOCOL = "protocol"
    INVALID_ACTION = "invalid_action"
    UNSUPPORTED_MODE = "unsupported_mode"
    ACTION_TIMEOUT = "action_timeout"
    INTERNAL = "internal"
    HARDWARE_FAULT = "hardware_fault"
    CLOSED = "closed"


def is_compatible_version(version: str) -> bool:
    """True when ``version`` has the same major number as this package."""
    major, _, _rest = str(version).partition(".")
    try:
        return int(major) == PROTOCOL_MAJOR
    except ValueError:
        return False
