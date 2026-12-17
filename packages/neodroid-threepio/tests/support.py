"""Scripted fakes and message builders shared by the client tests (no network)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any
from unittest import mock

import numpy as np
import threepio
from neodroid_protocol.codec import dumps, encode_frame, loads
from neodroid_protocol.types import FrameHeader

CAMERA_WIDTH = 4
CAMERA_HEIGHT = 4
IMAGE_BYTES = CAMERA_WIDTH * CAMERA_HEIGHT * 3
NEXT_OBS_KEYS = tuple(
    [
        "neodroid/tick",
        "neodroid/t_capture_ns",
        "neodroid/dt_ns",
        "neodroid/request_seq",
        "neodroid/prev_action_seq",
        "neodroid/prev_action_t_apply_ns",
    ]
)


def manifest_dict() -> dict[str, Any]:
    """A manifest that satisfies contract §5 with small cameras for fast tests."""
    return {
        "station": "mock",
        "api_version": "2.0",
        "rate_hz": 15.0,
        "capabilities": ["reset", "step", "spec", "record", "datasets"],
        "action_modes": _action_modes(),
        "observations": _observation_specs(),
        "diagnostics": _diagnostic_specs(),
        "cameras": _camera_specs(),
        "recording": {"formats": ["v2.1", "v3.0"], "datasets_port": 9091},
        "build": {"artoo": "0.1.0", "protocol": "2.0", "station_config": "test"},
    }


def _action_modes() -> dict[str, Any]:
    return {
        "joint_velocity": {
            "shape": [8],
            "dtype": "float32",
            "names": [f"joint_velocity_{index}" for index in range(1, 8)] + ["gripper_position"],
            "frame": "joint",
            "normalization": "max_abs",
            "scales": [0.2] * 7,
        },
        "cartesian_velocity": {
            "shape": [7],
            "dtype": "float32",
            "names": [
                "linear_velocity_x",
                "linear_velocity_y",
                "linear_velocity_z",
                "angular_velocity_x",
                "angular_velocity_y",
                "angular_velocity_z",
                "gripper_position",
            ],
            "frame": "base",
            "normalization": "l2",
            "scales": [0.075, 0.075, 0.075, 0.15, 0.15, 0.15],
        },
    }


def _observation_specs() -> dict[str, Any]:
    return {
        "observation/joint_position": {"shape": [7], "dtype": "float32"},
        "observation/joint_velocity": {"shape": [7], "dtype": "float32"},
        "observation/gripper_position": {"shape": [1], "dtype": "float32"},
        "observation/joint_target": {"shape": [7], "dtype": "float32"},
    }


def _diagnostic_specs() -> dict[str, Any]:
    return {key: {"shape": [], "dtype": "int64"} for key in NEXT_OBS_KEYS}


def _camera_specs() -> dict[str, Any]:
    return {
        "observation/wrist_image_left": {
            "width": CAMERA_WIDTH,
            "height": CAMERA_HEIGHT,
            "encoding": "rgb8",
        },
        "observation/exterior_image_1_left": {
            "width": CAMERA_WIDTH,
            "height": CAMERA_HEIGHT,
            "encoding": "rgb8",
        },
    }


def welcome_message(manifest: dict[str, Any] | None = None, api_version: str = "2.0") -> str:
    """One ``welcome`` text message carrying a manifest."""
    body = {
        "type": "welcome",
        "api_version": api_version,
        "session_id": "test-session",
        "server": {"name": "artoo", "version": "0.1.0"},
        "manifest": manifest_dict() if manifest is None else manifest,
    }
    return dumps(body)


def default_values() -> dict[str, list[float]]:
    """One valid ``values`` mapping covering every manifest observation."""
    return {
        "observation/joint_position": [0.0, -0.628, 0.0, -2.0, 0.0, 2.0, 0.0],
        "observation/joint_velocity": [0.0] * 7,
        "observation/gripper_position": [0.0],
        "observation/joint_target": [0.0, -0.6, 0.0, -1.9, 0.0, 1.9, 0.0],
    }


def image_entry(key: str) -> dict[str, Any]:
    return {
        "key": key,
        "t_capture_ns": 123456700,
        "width": CAMERA_WIDTH,
        "height": CAMERA_HEIGHT,
        "encoding": "rgb8",
        "bytes": IMAGE_BYTES,
    }


def default_images() -> list[dict[str, Any]]:
    return [
        image_entry("observation/wrist_image_left"),
        image_entry("observation/exterior_image_1_left"),
    ]


def observation_message(
    request_seq: int,
    tick: int = 1,
    values: dict[str, Any] | None = None,
    images: list[dict[str, Any]] | None = None,
    warnings: list[str] | None = None,
    prev_action: Any = "auto",
    dt_ns: int = 66666667,
) -> str:
    """One ``observation`` text message (frames are built separately)."""
    if prev_action == "auto":
        prev_action = None if tick == 0 else {"seq": request_seq, "t_apply_ns": 123450000}
    body = {
        "type": "observation",
        "request_seq": request_seq,
        "data": {
            "tick": tick,
            "t_capture_ns": 123456789,
            "dt_ns": dt_ns,
            "prev_action": prev_action,
            "values": default_values() if values is None else values,
            "images": default_images() if images is None else images,
            "warnings": [] if warnings is None else warnings,
        },
    }
    return dumps(body)


def image_frame(
    key: str,
    obs_seq: int,
    width: int = CAMERA_WIDTH,
    height: int = CAMERA_HEIGHT,
    payload: bytes | None = None,
) -> bytes:
    """One encoded binary image frame matching the test manifest camera."""
    data = bytes([7]) * (width * height * 3) if payload is None else payload
    header = FrameHeader(
        key=key,
        obs_seq=obs_seq,
        t_capture_ns=123456700,
        width=width,
        height=height,
    )
    return encode_frame(header, data)


def frames_for(obs_seq: int, images: list[dict[str, Any]]) -> list[bytes]:
    return [image_frame(entry["key"], obs_seq) for entry in images]


def observation_script(
    request_seq: int,
    images: list[dict[str, Any]] | None = None,
    **fields: Any,
) -> list[str | bytes]:
    """The text message plus its binary frames, in wire order."""
    entries = default_images() if images is None else images
    return [observation_message(request_seq, images=entries, **fields)] + frames_for(request_seq, entries)


def spec_response_message(request_seq: int, **fields: Any) -> str:
    data = {
        "control_rate_hz": 15.0,
        "achieved_rate_hz": 14.97,
        "n_ticks": 20,
        "late_actions": 0,
        "action_normalizations": 0,
        "tick_jitter_ms": 1.4,
        "build": {"artoo": "0.1.0", "protocol": "2.0"},
    }
    data.update(fields)
    return dumps({"type": "spec_response", "request_seq": request_seq, "data": data})


def error_message(code: str, message: str = "boom", recoverable: bool = False) -> str:
    return dumps({"type": "error", "code": code, "message": message, "recoverable": recoverable})


def status_message(level: str = "warning", code: str = "late_action", message: str = "late") -> str:
    return dumps({"type": "status", "level": level, "code": code, "message": message})


class ScriptedTransport:
    """A fake ``Transport``: sends are recorded, ``recv`` replays the script."""

    def __init__(self, responses: Iterable[str | bytes] = ()) -> None:
        self.responses: list[str | bytes] = list(responses)
        self.sent: list[str] = []
        self.closed = False
        self.close_calls = 0
        self.recv_timeouts: list[float | None] = []

    def send_text(self, text: str) -> None:
        if self.closed:
            raise threepio.Disconnected("send on a closed fake transport")
        self.sent.append(text)

    def recv(self, timeout_s: float | None = None) -> str | bytes:
        self.recv_timeouts.append(timeout_s)
        if not self.responses:
            raise threepio.Disconnected("fake transport script is exhausted")
        return self.responses.pop(0)

    def close(self) -> None:
        self.closed = True
        self.close_calls += 1

    @property
    def sent_messages(self) -> list[dict[str, Any]]:
        return [loads(text) for text in self.sent]


def make_robot(transport: ScriptedTransport, **options: Any) -> threepio.Robot:
    """Build a ``Robot`` around a fake transport instead of a real socket."""
    settings: dict[str, Any] = {
        "host": "127.0.0.1",
        "port": 1,
        "rate": 15.0,
        "timeout": 5.0,
    }
    settings.update(options)
    with mock.patch("threepio.robot.WebSocketTransport", return_value=transport):
        return threepio.Robot(**settings)


def joint_position_array() -> np.ndarray:
    return np.asarray(default_values()["observation/joint_position"], dtype=np.float32)
