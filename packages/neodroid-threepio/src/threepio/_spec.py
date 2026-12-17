"""Validate the ``spec_response`` data, including its optional recording block."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .exceptions import ProtocolError


def parse_spec_response(message: Mapping[str, Any], seq: int) -> dict[str, Any]:
    """Return the spec data after checking the fields the client relies on."""
    if message.get("request_seq") != seq:
        raise ProtocolError("spec_response does not answer the spec request")
    data = message.get("data")
    if not isinstance(data, Mapping):
        raise ProtocolError("spec_response has no data object")
    for key in ("achieved_rate_hz", "tick_jitter_ms"):
        if not _finite_number(data.get(key)):
            raise ProtocolError(f"spec_response field {key!r} must be a finite number")
    recording = data.get("recording")
    if recording is not None:
        _check_recording(recording)
    return dict(data)


def _check_recording(raw: Any) -> None:
    if not isinstance(raw, Mapping):
        raise ProtocolError("spec_response recording must be an object")
    if not isinstance(raw.get("active"), bool):
        raise ProtocolError("spec_response recording.active must be a boolean")
    for key in ("dataset", "format"):
        value = raw.get(key)
        if value is not None and not isinstance(value, str):
            raise ProtocolError(f"spec_response recording.{key} must be a string or null")


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))
