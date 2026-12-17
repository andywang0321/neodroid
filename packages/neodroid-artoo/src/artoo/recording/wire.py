"""The session's recording face: record_* requests, pending capture and the spec block.

``Session`` keeps its protocol loop free of recording detail: it hands each
``record_*`` request to :class:`RecordingWire`, captures the record-resolution
pending observation through :meth:`RecordingWire.capture`, and reports the
``recording`` spec block. A ``None`` recorder means recording is unavailable
(the mock station); every ``record_*`` request then answers ``invalid_request``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NoReturn

import numpy as np
from neodroid_protocol import dumps

from ..hardware.contract import HardwareFault
from ..session_support import StationPort
from .recorder import Recorder
from .values import PendingObservation, RecordingError

#: The observation warning code for an episode aborted mid-step (space or writer failure).
RECORDING_ABORTED = "recording_aborted"


@dataclass(frozen=True)
class RecordingScene:
    """What the recording wire needs to know about the session at this instant."""

    station: StationPort | None
    tick: int
    reset_done: bool


class RecordingWire:
    """One session's recording face; a ``None`` recorder means recording is unavailable."""

    def __init__(self, recorder: Recorder | None, raise_fault: Callable[[HardwareFault], NoReturn]) -> None:
        self._recorder = recorder
        self._raise_fault = raise_fault

    def handles(self, kind: object) -> bool:
        """True for the three ``record_*`` request types."""
        return kind in ("record_start", "record_stop", "record_discard")

    def spec(self) -> dict[str, Any]:
        """The ``spec_response.data.recording`` block, present even without a recorder."""
        if self._recorder is None:
            return {"active": False, "dataset": None, "format": None}
        return self._recorder.spec()

    def abort(self) -> None:
        """Finalise any in-progress episode as aborted; session cleanup must not raise."""
        if self._recorder is not None:
            self._recorder.abort()

    async def handle(self, websocket: Any, message: Mapping[str, Any], seq: int, scene: RecordingScene) -> None:
        """Answer one ``record_*`` request; a capture fault ends the session via ``raise_fault``."""
        try:
            await self._handle(websocket, message, seq, scene)
        except RecordingError as error:
            await websocket.send(dumps(_error_message(seq, error)))

    def capture(
        self, station: StationPort, tick: int, t_capture_ns: int, values: Mapping[str, Any]
    ) -> HardwareFault | None:
        """While recording, capture record-resolution images and set this observation pending."""
        recorder = self._recorder
        if recorder is None or not recorder.active:
            return None
        images = record_images(station)
        if isinstance(images, HardwareFault):
            return images
        recorder.pending(PendingObservation(values=values, images=images, tick=tick, t_capture_ns=t_capture_ns))
        return None

    def record_step(
        self, station: StationPort, warnings: list[str], action: object, mode: str, t_apply_ns: int
    ) -> list[str]:
        """Pair the pending observation with the just-applied action; return the step warnings."""
        recorder = self._recorder
        if recorder is None or not recorder.active:
            return warnings
        canonical = _canonical_action(station, action, mode)
        raw = tuple(float(value) for value in action) if isinstance(action, (list, tuple)) else None
        try:
            recorder.step(canonical, mode, raw, t_apply_ns, tuple(warnings))
        except RecordingError:
            if recorder.active:
                recorder.abort()
            return [*warnings, RECORDING_ABORTED]
        return warnings

    async def _handle(self, websocket: Any, message: Mapping[str, Any], seq: int, scene: RecordingScene) -> None:
        kind = message.get("type")
        if kind == "record_start":
            await self._start(websocket, message, seq, scene)
        elif kind == "record_stop":
            await self._stop(websocket, message, seq)
        elif kind == "record_discard":
            await self._discard(websocket, seq)

    async def _start(self, websocket: Any, message: Mapping[str, Any], seq: int, scene: RecordingScene) -> None:
        recorder = self._recorder
        if recorder is None:
            raise RecordingError("invalid_request", "recording is not available")
        if not scene.reset_done or scene.station is None:
            raise RecordingError("invalid_request", "record_start requires a prior reset")
        dataset, task, fmt = _start_fields(message)
        data = recorder.start(dataset, task, fmt)
        captured = _captured(scene)
        if isinstance(captured, HardwareFault):
            recorder.abort()
            self._raise_fault(captured)
        recorder.pending(captured)
        await websocket.send(dumps({"type": "record_started", "request_seq": seq, "data": data}))

    async def _stop(self, websocket: Any, message: Mapping[str, Any], seq: int) -> None:
        outcome = message.get("outcome")
        if outcome not in ("success", "failure"):
            raise RecordingError("invalid_request", "record_stop requires outcome 'success' or 'failure'")
        recorder = self._recorder
        if recorder is None:
            raise RecordingError("invalid_request", "recording is not available")
        data = recorder.stop(outcome == "success")
        await websocket.send(dumps({"type": "record_stopped", "request_seq": seq, "data": data}))

    async def _discard(self, websocket: Any, seq: int) -> None:
        recorder = self._recorder
        if recorder is None:
            raise RecordingError("invalid_request", "recording is not available")
        data = recorder.discard()
        await websocket.send(dumps({"type": "record_discarded", "request_seq": seq, "data": data}))


def record_images(station: object) -> Mapping[str, np.ndarray] | HardwareFault:
    """Record-resolution frames from the station; a station without the method captures none."""
    getter = getattr(station, "record_images", None)
    if not callable(getter):
        return {}
    images = getter()
    if isinstance(images, HardwareFault):
        return images
    return dict(images)


def _captured(scene: RecordingScene) -> PendingObservation | HardwareFault:
    """Capture the fresh record-resolution observation that opens an episode."""
    station = scene.station
    if station is None:
        return HardwareFault("command", "there is no station to observe")
    values = station.observe()
    if isinstance(values, HardwareFault):
        return values
    images = record_images(station)
    if isinstance(images, HardwareFault):
        return images
    return PendingObservation(values=values, images=images, tick=scene.tick, t_capture_ns=time.monotonic_ns())


def _start_fields(message: Mapping[str, Any]) -> tuple[str, str, str]:
    dataset = message.get("dataset")
    task = message.get("task")
    fmt = message.get("format")
    if not isinstance(dataset, str) or not dataset:
        raise RecordingError("invalid_request", "record_start requires a non-empty string 'dataset'")
    if not isinstance(task, str) or not task.strip():
        raise RecordingError("invalid_request", "record_start requires a non-empty string 'task'")
    if not isinstance(fmt, str) or not fmt:
        raise RecordingError("invalid_request", "record_start requires a string 'format'")
    return dataset, task, fmt


def _canonical_action(station: StationPort, action: object, mode: str) -> tuple[float, ...] | None:
    """The canonical 8-vector of a non-hold step: from the station, or the joint action itself."""
    if action is None:
        return None
    getter = getattr(station, "last_canonical_action", None)
    if callable(getter):
        value = getter()
        if value is not None:
            return tuple(float(component) for component in value)
    if mode == "joint_velocity" and isinstance(action, (list, tuple)):
        return tuple(float(component) for component in action)
    return None


def _error_message(seq: int, error: RecordingError) -> dict[str, Any]:
    return {"type": "recording_error", "request_seq": seq, "code": error.code, "message": error.message}
