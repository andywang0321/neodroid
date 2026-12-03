"""The synchronous client: ``Robot`` owns one WebSocket session (m0 §W3).

Wire details live in ``neodroid_protocol``; observation assembly lives in
``_observation``. This module is the composition root for the client.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from neodroid_protocol.codec import dumps, loads
from neodroid_protocol.types import API_VERSION, DEFAULT_PORT, DEFAULT_RATE_HZ, Manifest

from ._observation import assemble_observation, parse_observation
from ._version import __version__
from .droid import action_from
from .exceptions import Disconnected, ProtocolError, ThreepioError, error_from_message
from .manifest import manifest_from_welcome
from .transport import WebSocketTransport

CLIENT_NAME = "threepio"
DEFAULT_IMAGE_SIZE = (320, 180)
DEFAULT_TIMEOUT_S = 5.0


class Robot:
    """A synchronous client for one station session (contract §3, §4, §9)."""

    def __init__(
        self,
        host: str = "10.42.0.1",
        port: int = DEFAULT_PORT,
        rate: float = DEFAULT_RATE_HZ,
        image_size: tuple[int, int] | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        width, height = _image_size(image_size)
        _check_rate(rate)
        self._next_seq = 0
        self._warnings: list[str] = []
        self._closed = False
        self._transport = WebSocketTransport(host, port, timeout_s=timeout)
        try:
            self._manifest = self._handshake(rate, width, height)
        except Exception:
            self._transport.close()
            raise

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
        warnings, self._warnings = self._warnings, []
        return warnings

    def reset(self) -> dict[str, Any]:
        """Reset the station and return the tick-zero observation."""
        return self._exchange("reset", None)

    def step(self, action: object = None) -> dict[str, Any]:
        """Send one action (or ``None`` to hold) and return the next observation."""
        canonical = action_from(action) if action is not None else None
        return self._exchange("step", canonical)

    def spec(self) -> dict[str, Any]:
        """Return the station's timing and build report."""
        seq = self._take_seq()
        self._send({"type": "spec", "seq": seq})
        return _parse_spec_response(self._wait_for("spec_response"), seq)

    def close(self) -> None:
        """Send ``close`` and drop the connection; safe to call twice."""
        if self._closed:
            return
        self._closed = True
        try:
            self._send({"type": "close"})
        except ThreepioError:
            pass
        finally:
            self._transport.close()

    def __enter__(self) -> Robot:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _exchange(self, kind: str, action: np.ndarray | None) -> dict[str, Any]:
        seq = self._take_seq()
        request: dict[str, Any] = {"type": kind, "seq": seq}
        if kind == "step":
            request["action"] = None if action is None else [float(value) for value in action]
        self._send(request)
        return self._receive_observation(seq)

    def _handshake(self, rate: float, width: int, height: int) -> Manifest:
        self._send(
            {
                "type": "hello",
                "api_version": API_VERSION,
                "client": {"name": CLIENT_NAME, "version": __version__},
                "rate_hz": rate,
                "config": {"image_width": width, "image_height": height},
            }
        )
        return manifest_from_welcome(self._wait_for("welcome"))

    def _receive_observation(self, seq: int) -> dict[str, Any]:
        parsed = parse_observation(self._wait_for("observation"), seq)
        frames = self._read_frames(len(parsed.images))
        self._warnings.extend(parsed.warnings)
        return assemble_observation(parsed, frames, self._manifest)

    def _read_frames(self, count: int) -> list[bytes]:
        frames: list[bytes] = []
        for _ in range(count):
            frame = self._transport.recv()
            if not frame:
                raise Disconnected("the station closed the connection")
            if not isinstance(frame, bytes):
                raise ProtocolError("expected a binary image frame, received a text message")
            frames.append(frame)
        return frames

    def _take_seq(self) -> int:
        seq = self._next_seq
        self._next_seq += 1
        return seq

    def _send(self, message: Mapping[str, Any]) -> None:
        try:
            text = dumps(message)
        except ValueError as exc:
            raise ProtocolError(f"cannot encode the request: {exc}") from exc
        self._transport.send_text(text)

    def _read_message(self) -> dict[str, Any]:
        message = self._transport.recv()
        if isinstance(message, bytes):
            raise ProtocolError("expected a text message, received a binary image frame")
        if not message:
            raise Disconnected("the station closed the connection")
        try:
            return loads(message)
        except ValueError as exc:
            raise ProtocolError(f"invalid message from the station: {exc}") from exc

    def _wait_for(self, kind: str) -> dict[str, Any]:
        while True:
            message = self._read_message()
            message_kind = _message_type(message)
            if message_kind == "status":
                self._absorb_status(message)
            elif message_kind == "error":
                raise error_from_message(message)
            elif message_kind == kind:
                return message
            elif message_kind == "closed":
                raise Disconnected("the station closed the session")
            else:
                raise ProtocolError(f"expected a {kind!r} message, received {message_kind!r}")

    def _absorb_status(self, message: Mapping[str, Any]) -> None:
        level = message.get("level")
        code = message.get("code")
        if level not in ("info", "warning") or not isinstance(code, str):
            raise ProtocolError("malformed status message")
        if level == "warning":
            self._warnings.append(code)


def _message_type(message: Mapping[str, Any]) -> str:
    kind = message.get("type")
    if not isinstance(kind, str):
        raise ProtocolError("protocol message has no string 'type'")
    return kind


def _parse_spec_response(message: Mapping[str, Any], seq: int) -> dict[str, Any]:
    if message.get("request_seq") != seq:
        raise ProtocolError("spec_response does not answer the spec request")
    data = message.get("data")
    if not isinstance(data, Mapping):
        raise ProtocolError("spec_response has no data object")
    for key in ("achieved_rate_hz", "tick_jitter_ms"):
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ProtocolError(f"spec_response field {key!r} must be a finite number")
    return dict(data)


def _image_size(image_size: tuple[int, int] | None) -> tuple[int, int]:
    if image_size is None:
        return DEFAULT_IMAGE_SIZE
    try:
        width, height = image_size
    except (TypeError, ValueError) as exc:
        raise ProtocolError("image_size must be a (width, height) pair") from exc
    if not _positive_int(width) or not _positive_int(height):
        raise ProtocolError("image_size must contain positive integers")
    return width, height


def _positive_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


def _check_rate(rate: float) -> None:
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(float(rate)) or rate <= 0:
        raise ProtocolError("rate must be a finite positive number")
