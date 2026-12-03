"""The client-side exception hierarchy and the wire-code mapping (contract §8)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class ThreepioError(Exception):
    """Base class for every error the client raises."""


class Disconnected(ThreepioError):
    """The connection is closed, or the station cannot be reached."""


class SessionBusy(ThreepioError):
    """Another client owns the station."""


class ProtocolError(ThreepioError):
    """The peer broke the wire contract, or the client rejected a message."""


class ActionTimeout(ThreepioError):
    """The station stopped accepting actions within its hard timeout."""


class StationError(ThreepioError):
    """A station fault without a more specific client exception."""

    def __init__(self, code: str, message: str, recoverable: bool = True) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.recoverable = recoverable


_SESSION_BUSY = "session_busy"
_PROTOCOL_CODES = frozenset({"api_version", "protocol", "invalid_action"})
_ACTION_TIMEOUT = "action_timeout"


def error_from_message(message: Mapping[str, Any]) -> ThreepioError:
    """Map one wire ``error`` message (contract §4, §8) to its client exception."""
    code = _string_field(message, "code", required=True)
    text = _string_field(message, "message", required=False)
    recoverable = _bool_field(message, "recoverable")
    if code == _SESSION_BUSY:
        return SessionBusy(text or code)
    if code in _PROTOCOL_CODES:
        return ProtocolError(f"{code}: {text}" if text else code)
    if code == _ACTION_TIMEOUT:
        return ActionTimeout(text or code)
    return StationError(code, text, recoverable)


def _string_field(message: Mapping[str, Any], key: str, required: bool) -> str:
    value = message.get(key, "" if not required else None)
    if not isinstance(value, str):
        raise ProtocolError(f"error message field {key!r} must be a string")
    return value


def _bool_field(message: Mapping[str, Any], key: str) -> bool:
    value = message.get(key, True)
    if not isinstance(value, bool):
        raise ProtocolError(f"error message field {key!r} must be a boolean")
    return value
