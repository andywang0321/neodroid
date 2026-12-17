"""The synchronous client: ``Robot`` owns one WebSocket session (m0 §W3).

Wire details live in ``neodroid_protocol``; observation assembly lives in
``_observation``. This module is the composition root for the client.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from neodroid_protocol.types import API_VERSION, DEFAULT_PORT, DEFAULT_RATE_HZ, Manifest

from ._channel import Channel
from ._observation import assemble_observation, parse_observation
from ._spec import parse_spec_response
from ._validation import check_rate, check_timeout
from ._validation import image_size as _image_size
from ._version import __version__
from .datasets import DatasetService
from .droid import DEFAULT_ACTION_MODE, action_from, action_vector, resolve_action_mode
from .exceptions import ActionTimeout, ProtocolError, RecordingError, StationError, ThreepioError
from .manifest import manifest_from_welcome
from .recording import (
    DEFAULT_RECORDING_FORMAT,
    RecordingHandle,
    parse_record_discarded,
    parse_record_started,
    parse_record_stopped,
)
from .transport import WebSocketTransport

CLIENT_NAME = "threepio"
DEFAULT_TIMEOUT_S = 5.0
DEFAULT_READINESS_TIMEOUT_S = 30.0


class Robot:
    """A synchronous client for one station session (contract §3, §4, §9)."""

    def __init__(
        self,
        host: str = "10.42.0.1",
        port: int = DEFAULT_PORT,
        rate: float = DEFAULT_RATE_HZ,
        image_size: tuple[int, int] | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        readiness_timeout: float = DEFAULT_READINESS_TIMEOUT_S,
    ) -> None:
        width, height = _image_size(image_size)
        check_rate(rate)
        check_timeout(timeout, "timeout")
        check_timeout(readiness_timeout, "readiness_timeout")
        self._timeout = float(timeout)
        self._readiness_timeout = float(readiness_timeout)
        self._closed = False
        self._recording: RecordingHandle | None = None
        self._channel = Channel(WebSocketTransport(host, port, timeout_s=timeout))
        try:
            self._manifest = self._handshake(rate, width, height)
        except Exception:
            self._channel.close()
            raise
        self._datasets = DatasetService(host, self._manifest.recording.datasets_port)

    @property
    def manifest(self) -> Manifest:
        """The validated manifest the station sent in ``welcome``."""
        return self._manifest

    @property
    def control_rate(self) -> float:
        """The station-reported effective control rate, in hertz."""
        return self._manifest.rate_hz

    @property
    def last_warnings(self) -> list[str]:
        """Warning codes received since the previous read; reading drains them."""
        return self._channel.warnings

    @property
    def active_recording(self) -> RecordingHandle | None:
        """The recording handle that is currently open, if any."""
        return self._recording

    def reset(self) -> dict[str, Any]:
        """Reset the station and return the tick-zero observation.

        A reset aborts an in-progress recording on the station, so an active
        ``RecordingHandle`` becomes inactive. Uses the readiness timeout: the
        first reset may have to wait for a cold or idle station to warm its
        hardware.
        """
        self._recording = None
        return self._exchange("reset", timeout_s=self._readiness_timeout)

    def wait_ready(self, timeout_s: float | None = None) -> str:
        """Wait until the station lifecycle is warm; return its state.

        Returns ``"ready"`` for stations without a lifecycle block.
        """
        remaining = self._readiness_timeout if timeout_s is None else timeout_s
        check_timeout(remaining, "timeout_s")
        deadline = time.monotonic() + remaining
        state = "ready"
        while time.monotonic() < deadline:
            raw = self.spec().get("lifecycle")
            lifecycle: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
            state = lifecycle.get("state", "ready")
            if state == "fault":
                detail = lifecycle.get("last_error") or "station hardware fault"
                raise StationError("hardware_fault", str(detail), recoverable=True)
            if state in ("ready", "idle", "active"):
                return str(state)
            time.sleep(0.05)
        raise ActionTimeout(f"the station did not become ready within {remaining:g} s (state {state!r})")

    def step(self, action: object = None, action_mode: str = DEFAULT_ACTION_MODE) -> dict[str, Any]:
        """Send one action in ``action_mode`` (or ``None`` to hold) and return the next observation.

        ``None`` holds and ignores ``action_mode``. A mapping action picks its
        mode from ``arm.joint_velocity`` or ``arm.cartesian_velocity``; any other
        action is a vector in ``action_mode``. The mode must be advertised in the
        manifest and the action must match that mode's declared shape.
        """
        if action is None:
            return self._exchange("step")
        mode, vector = self._canonical_action(action, action_mode)
        return self._exchange("step", vector, mode)

    def spec(self) -> dict[str, Any]:
        """Return the station's timing, build and recording report."""
        seq = self._channel.request("spec")
        return parse_spec_response(self._channel.wait_for("spec_response"), seq)

    def start_recording(self, dataset: str, task: str, format: str = DEFAULT_RECORDING_FORMAT) -> RecordingHandle:
        """Start an episode in ``dataset`` (a new dataset takes ``format``).

        Raises ``RecordingError`` when the station refuses the request; the
        session stays open. The returned handle is also a context manager (see
        ``recording``).
        """
        if self._recording is not None:
            raise RecordingError("already_recording", "a recording is already in progress")
        fields = {
            "dataset": _required_text(dataset, "dataset"),
            "task": _required_text(task, "task"),
            "format": _required_text(format, "format"),
        }
        seq = self._channel.request("record_start", fields)
        data = parse_record_started(self._channel.wait_for("record_started"), seq)
        handle = RecordingHandle(self, data["dataset"], data["task"], data["format"], data["episode_index"])
        self._recording = handle
        return handle

    def stop_recording(self, success: bool = True) -> dict[str, Any]:
        """Commit the active episode (success or failure) and return the ``record_stopped`` data."""
        if self._recording is None:
            raise RecordingError("not_recording", "no recording is in progress")
        if not isinstance(success, bool):
            raise ProtocolError("success must be a boolean")
        outcome = "success" if success else "failure"
        seq = self._channel.request("record_stop", {"outcome": outcome})
        try:
            data = parse_record_stopped(self._channel.wait_for("record_stopped"), seq)
        except RecordingError as exc:
            if exc.code == "not_recording":
                self._recording = None
            raise
        self._recording = None
        return data

    def discard_recording(self) -> dict[str, Any]:
        """Drop the active in-progress episode and return the ``record_discarded`` data."""
        if self._recording is None:
            raise RecordingError("not_recording", "no recording is in progress")
        seq = self._channel.request("record_discard")
        try:
            data = parse_record_discarded(self._channel.wait_for("record_discarded"), seq)
        except RecordingError as exc:
            if exc.code == "not_recording":
                self._recording = None
            raise
        self._recording = None
        return data

    def recording(self, dataset: str, task: str, format: str = DEFAULT_RECORDING_FORMAT) -> RecordingHandle:
        """Start a recording and return its context-manager handle (same as ``start_recording``)."""
        return self.start_recording(dataset, task, format)

    def datasets(self) -> list[dict[str, Any]]:
        """List the datasets on the station's dataset service; ``DatasetError`` when it is disabled."""
        return self._datasets.datasets()

    def download_dataset(self, name: str, dest: str | Path) -> Path:
        """Download dataset ``name`` as a tar.gz archive to ``dest``; return the archive path.

        ``dest`` may be an existing directory (the archive is written as
        ``<name>.tar.gz`` inside it) or an archive file path. The archive is not
        extracted; that is left to the caller. Raises ``DatasetError`` when the
        station exposes no dataset service.
        """
        return self._datasets.download(name, dest)

    def delete_dataset(self, name: str) -> dict[str, Any]:
        """Delete dataset ``name`` on the station's dataset service; ``DatasetError`` when disabled."""
        return self._datasets.delete(name)

    def close(self) -> None:
        """Send ``close`` and drop the connection; safe to call twice."""
        if self._closed:
            return
        self._closed = True
        self._recording = None
        try:
            self._channel.send({"type": "close"})
        except ThreepioError:
            pass
        finally:
            self._channel.close()

    def __enter__(self) -> Robot:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _exchange(
        self,
        kind: str,
        action: np.ndarray | None = None,
        action_mode: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        if kind == "step":
            fields["action"] = None if action is None else [float(value) for value in action]
            if action_mode is not None:
                fields["action_mode"] = action_mode
        seq = self._channel.request(kind, fields)
        return self._receive_observation(seq, timeout_s)

    def _canonical_action(self, action: object, action_mode: str) -> tuple[str, np.ndarray]:
        mode = resolve_action_mode(action, action_mode)
        spec = self._manifest.action_modes.get(mode)
        if spec is None:
            advertised = sorted(self._manifest.action_modes)
            raise ProtocolError(f"action mode {mode!r} is not advertised by the station; advertised: {advertised}")
        vector = action_from(action, mode) if isinstance(action, Mapping) else action_vector(action, spec.shape[0])
        if vector.shape != spec.shape:
            raise ProtocolError(f"action has shape {vector.shape}; mode {mode!r} declares {spec.shape}")
        return mode, vector

    def _handshake(self, rate: float, width: int, height: int) -> Manifest:
        self._channel.send(
            {
                "type": "hello",
                "api_version": API_VERSION,
                "client": {"name": CLIENT_NAME, "version": __version__},
                "rate_hz": rate,
                "config": {"image_width": width, "image_height": height},
            }
        )
        return manifest_from_welcome(self._channel.wait_for("welcome"))

    def _receive_observation(self, seq: int, timeout_s: float | None = None) -> dict[str, Any]:
        parsed = parse_observation(self._channel.wait_for("observation", timeout_s), seq)
        frames = [self._channel.recv_frame(timeout_s) for _ in range(len(parsed.images))]
        self._channel.add_warnings(parsed.warnings)
        return assemble_observation(parsed, frames, self._manifest)


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ProtocolError(f"{label} must be a non-empty string")
    return value
