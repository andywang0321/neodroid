"""The request/reply channel under ``Robot``: sequence numbers, status and errors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from neodroid_protocol.codec import dumps, loads

from .exceptions import (
    Disconnected,
    ProtocolError,
    error_from_message,
    recording_error_from_message,
)
from .transport import Transport


class Channel:
    """One transport: send requests with sequence numbers and read their replies."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport
        self._next_seq = 0
        self._warnings: list[str] = []

    @property
    def warnings(self) -> list[str]:
        """Warning codes received since the previous read; reading drains them."""
        warnings, self._warnings = self._warnings, []
        return warnings

    def add_warnings(self, warnings: list[str] | tuple[str, ...]) -> None:
        self._warnings.extend(warnings)

    def request(self, kind: str, fields: Mapping[str, Any] | None = None) -> int:
        """Send one request message and return its sequence number."""
        seq = self._next_seq
        self._next_seq += 1
        message: dict[str, Any] = {"type": kind, "seq": seq}
        if fields:
            message.update(fields)
        self.send(message)
        return seq

    def send(self, message: Mapping[str, Any]) -> None:
        """Encode and send one text message; encoding failures are protocol errors."""
        try:
            text = dumps(message)
        except ValueError as exc:
            raise ProtocolError(f"cannot encode the request: {exc}") from exc
        self._transport.send_text(text)

    def wait_for(self, kind: str, timeout_s: float | None = None) -> dict[str, Any]:
        """Read messages until ``kind`` arrives; status is absorbed, errors raise."""
        while True:
            message = self._read_message(timeout_s)
            message_kind = _message_type(message)
            if message_kind == "status":
                self._absorb_status(message)
            elif message_kind == "error":
                raise error_from_message(message)
            elif message_kind == "recording_error":
                raise recording_error_from_message(message)
            elif message_kind == kind:
                return message
            elif message_kind == "closed":
                raise Disconnected("the station closed the session")
            else:
                raise ProtocolError(f"expected a {kind!r} message, received {message_kind!r}")

    def recv_frame(self, timeout_s: float | None = None) -> bytes:
        """Read one binary image frame that follows an observation message."""
        frame = self._transport.recv(timeout_s)
        if not frame:
            raise Disconnected("the station closed the connection")
        if not isinstance(frame, bytes):
            raise ProtocolError("expected a binary image frame, received a text message")
        return frame

    def close(self) -> None:
        """Close the underlying transport."""
        self._transport.close()

    def _read_message(self, timeout_s: float | None = None) -> dict[str, Any]:
        message = self._transport.recv(timeout_s)
        if isinstance(message, bytes):
            raise ProtocolError("expected a text message, received a binary image frame")
        if not message:
            raise Disconnected("the station closed the connection")
        try:
            return loads(message)
        except ValueError as exc:
            raise ProtocolError(f"invalid message from the station: {exc}") from exc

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
