"""Recording wire replies and the handle returned by ``Robot.start_recording``.

A station ``recording_error`` reply becomes ``RecordingError`` (``.code``,
``.message``); the session stays open and the in-progress recording state is
kept so the caller can retry or discard.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import TracebackType
from typing import TYPE_CHECKING, Any

from .exceptions import ProtocolError, RecordingError, ThreepioError

if TYPE_CHECKING:
    from .robot import Robot

DEFAULT_RECORDING_FORMAT = "v3.0"


class RecordingHandle:
    """One started episode; ``stop`` commits it and ``discard`` drops it.

    Returned by ``Robot.start_recording`` and ``Robot.recording``; usable as a
    context manager. Leaving the ``with`` block with the episode still active
    discards it.
    """

    def __init__(self, robot: Robot, dataset: str, task: str, format: str, episode_index: int) -> None:
        self._robot = robot
        self.dataset = dataset
        self.task = task
        self.format = format
        self.episode_index = episode_index

    @property
    def active(self) -> bool:
        """True while this handle is the robot's open recording."""
        return self._robot._recording is self

    def stop(self, success: bool = True) -> dict[str, Any]:
        """Commit the episode as success or failure; return the ``record_stopped`` data."""
        self._require_active()
        return self._robot.stop_recording(success=success)

    def discard(self) -> dict[str, Any]:
        """Drop the in-progress episode; return the ``record_discarded`` data."""
        self._require_active()
        return self._robot.discard_recording()

    def __enter__(self) -> RecordingHandle:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if not self.active:
            return
        try:
            self.discard()
        except ThreepioError:
            if exc_type is None:
                raise

    def _require_active(self) -> None:
        if not self.active:
            raise RecordingError("not_recording", "this recording handle is no longer active")


def parse_record_started(message: Mapping[str, Any], seq: int) -> dict[str, Any]:
    """Validate a ``record_started`` reply and return its episode description."""
    data = _reply_data(message, "record_started", seq)
    return {
        "dataset": _string(data, "dataset"),
        "format": _string(data, "format"),
        "task": _string(data, "task"),
        "episode_index": _uint(data, "episode_index"),
    }


def parse_record_stopped(message: Mapping[str, Any], seq: int) -> dict[str, Any]:
    """Validate a ``record_stopped`` reply and return the committed episode result."""
    data = _reply_data(message, "record_stopped", seq)
    outcome = _string(data, "outcome")
    if outcome not in ("success", "failure"):
        raise ProtocolError(f"record_stopped outcome must be 'success' or 'failure', got {outcome!r}")
    return {
        "dataset": _string(data, "dataset"),
        "format": _string(data, "format"),
        "episode_index": _uint(data, "episode_index"),
        "outcome": outcome,
        "success": _number(data, "success"),
        "frames": _uint(data, "frames"),
    }


def parse_record_discarded(message: Mapping[str, Any], seq: int) -> dict[str, Any]:
    """Validate a ``record_discarded`` reply and return the dropped episode description."""
    data = _reply_data(message, "record_discarded", seq)
    return {
        "dataset": _string(data, "dataset"),
        "format": _string(data, "format"),
        "episode_index": _uint(data, "episode_index"),
    }


def _reply_data(message: Mapping[str, Any], kind: str, seq: int) -> Mapping[str, Any]:
    if message.get("type") != kind:
        raise ProtocolError(f"expected a {kind!r} message, got {message.get('type')!r}")
    if message.get("request_seq") != seq:
        raise ProtocolError(f"{kind} does not answer request {seq}")
    data = message.get("data")
    if not isinstance(data, Mapping):
        raise ProtocolError(f"{kind} has no data object")
    return data


def _string(data: Mapping[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ProtocolError(f"recording reply field {key!r} must be a non-empty string")
    return value


def _uint(data: Mapping[str, Any], key: str) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProtocolError(f"recording reply field {key!r} must be a non-negative integer")
    return value


def _number(data: Mapping[str, Any], key: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError(f"recording reply field {key!r} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ProtocolError(f"recording reply field {key!r} must be a finite number")
    return number
