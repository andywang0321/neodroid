"""Recorder values and pure helpers: the error, the pending observation, start validation.

The action/hold conversion lives here too, so the state machine in
:mod:`artoo.recording.recorder` reads as a sequence of steps over plain values.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..manifest import RECORDING_FORMATS
from .store import is_valid_name

DOF = 7


class RecordingError(Exception):
    """An expected recording failure: a wire ``recording_error`` code and message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PendingObservation:
    """The observation the client last saw: station values, record images, tick and time."""

    values: Mapping[str, Any]
    images: Mapping[str, np.ndarray]
    tick: int
    t_capture_ns: int


def start_problem(dataset: object, task: object, fmt: object) -> RecordingError | None:
    """The reason ``record_start`` cannot be accepted, or ``None`` when the fields are valid."""
    if not isinstance(dataset, str) or not is_valid_name(dataset):
        return RecordingError("invalid_request", f"invalid dataset name {dataset!r}")
    if not isinstance(task, str) or not task.strip():
        return RecordingError("invalid_request", "task must be a non-empty string")
    if not isinstance(fmt, str) or fmt not in RECORDING_FORMATS:
        return RecordingError("invalid_format", f"format must be one of {list(RECORDING_FORMATS)}, got {fmt!r}")
    return None


def free_gb(path: Path) -> float:
    """Free space at ``path`` (or its nearest existing parent), in GiB."""
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free / (1024.0**3)


def step_action(
    action: Sequence[float] | None,
    mode: str,
    raw_action: tuple[float, ...] | None,
    values: Mapping[str, Any],
) -> tuple[tuple[float, ...], str, tuple[float, ...]]:
    """The canonical 8-vector, recorded action mode and raw action for one frame.

    A ``None`` action is the hold convention: zero joint velocity with the
    measured gripper, recorded as a joint-velocity action. When the station
    could not name the canonical action (no ``last_canonical_action``) the same
    do-nothing vector is the recorded action, with the incoming mode kept.
    """
    if action is None:
        canonical = (0.0,) * DOF + (measured_gripper(values),)
        if raw_action is None:
            return canonical, "joint_velocity", canonical
        return canonical, mode, tuple(float(value) for value in raw_action)
    canonical = tuple(float(value) for value in action)
    raw = tuple(float(value) for value in raw_action) if raw_action is not None else canonical
    return canonical, mode, raw


def measured_gripper(values: Mapping[str, Any]) -> float:
    """The measured gripper position from a station observation mapping."""
    raw = values.get("observation/gripper_position", values.get("gripper_position"))
    if raw is None:
        return 0.0
    return float(np.asarray(raw, dtype=np.float64).reshape(-1)[0])


def plain_key(key: str) -> str:
    """A station observation key without the ``observation/`` prefix the dataset uses."""
    for prefix in ("observation/", "observation."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key
