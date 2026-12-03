"""JSON message and binary image-frame codec (contract §1–§4, §10)."""

from __future__ import annotations

import json
import math
import struct
from typing import Any, Mapping, NoReturn, cast

from .types import (
    FRAME_ENCODINGS,
    FRAME_MAGIC,
    FRAME_VERSION,
    FrameHeader,
)

_PREFIX = struct.Struct("<BBBB")  # magic, version, encoding, key_len
_TRAILER = struct.Struct("<QQHH")  # obs_seq, t_capture_ns, width, height
_MAX_KEY_BYTES = 255
_MAX_DIMENSION = 0xFFFF
_MAX_UINT64 = 2**64 - 1
_PAYLOAD_CHANNELS = 3


def dumps(message: Mapping[str, Any]) -> str:
    """Serialise one protocol message to JSON text; non-finite numbers are invalid."""
    return json.dumps(dict(message), allow_nan=False)


def loads(text: str) -> dict[str, Any]:
    """Parse one protocol message; raise ``ValueError`` unless it is an object with ``type``."""
    try:
        message = json.loads(text, parse_constant=_reject_constant, parse_float=_parse_finite_float)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON message: {exc}") from exc
    if not isinstance(message, dict):
        raise ValueError("protocol message must be a JSON object")
    if "type" not in message:
        raise ValueError("protocol message is missing 'type'")
    return cast(dict[str, Any], message)


def encode_frame(header: FrameHeader, payload: bytes) -> bytes:
    """Serialise one image frame (contract §2); raise ``ValueError`` on any violation."""
    key_bytes = _encode_key(header.key)
    _check_encoding(header.encoding)
    _check_dimensions(header.width, header.height)
    _check_uint64(header.obs_seq, "obs_seq")
    _check_uint64(header.t_capture_ns, "t_capture_ns")
    if len(payload) != _payload_size(header.width, header.height):
        raise ValueError("frame payload length must equal width * height * 3")
    prefix = _PREFIX.pack(FRAME_MAGIC, FRAME_VERSION, header.encoding, len(key_bytes))
    trailer = _TRAILER.pack(header.obs_seq, header.t_capture_ns, header.width, header.height)
    return prefix + key_bytes + trailer + payload


def decode_frame(data: bytes) -> tuple[FrameHeader, bytes]:
    """Parse one image frame (contract §2); raise ``ValueError`` on any violation."""
    magic, version, encoding, key_len = _read_prefix(data)
    _check_magic_version(magic, version)
    _check_encoding(encoding)
    key, offset = _read_key(data, key_len)
    header = _read_header(data, offset, key, encoding)
    payload = data[offset + _TRAILER.size :]
    if len(payload) != _payload_size(header.width, header.height):
        raise ValueError("frame payload length does not match width * height * 3")
    return header, payload


def _reject_constant(token: str) -> NoReturn:
    raise ValueError(f"non-finite JSON number {token!r} is not allowed")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {token!r} is not allowed")
    return value


def _encode_key(key: str) -> bytes:
    try:
        key_bytes = key.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("frame key must be valid UTF-8") from exc
    if not key_bytes:
        raise ValueError("frame key must be non-empty")
    if len(key_bytes) > _MAX_KEY_BYTES:
        raise ValueError(f"frame key must be at most {_MAX_KEY_BYTES} UTF-8 bytes")
    return key_bytes


def _check_encoding(encoding: int) -> None:
    if isinstance(encoding, bool) or encoding not in FRAME_ENCODINGS:
        raise ValueError(f"unsupported frame encoding {encoding!r}")


def _check_dimensions(width: int, height: int) -> None:
    for value, name in ((width, "width"), (height, "height")):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= _MAX_DIMENSION:
            raise ValueError(f"frame {name} must be an integer in 1..{_MAX_DIMENSION}")


def _check_uint64(value: int, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _MAX_UINT64:
        raise ValueError(f"frame {label} must be an unsigned 64-bit integer")


def _payload_size(width: int, height: int) -> int:
    return width * height * _PAYLOAD_CHANNELS


def _read_prefix(data: bytes) -> tuple[int, int, int, int]:
    if len(data) < _PREFIX.size:
        raise ValueError("frame is too short for its fixed header")
    magic, version, encoding, key_len = _PREFIX.unpack_from(data)
    return magic, version, encoding, key_len


def _check_magic_version(magic: int, version: int) -> None:
    if magic != FRAME_MAGIC:
        raise ValueError(f"bad frame magic 0x{magic:02x}")
    if version != FRAME_VERSION:
        raise ValueError(f"unsupported frame version {version}")


def _read_key(data: bytes, key_len: int) -> tuple[str, int]:
    if key_len == 0:
        raise ValueError("frame key must be non-empty")
    offset = _PREFIX.size + key_len
    if len(data) < offset + _TRAILER.size:
        raise ValueError("frame is truncated inside the key or fixed header")
    try:
        key = data[_PREFIX.size : offset].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("frame key must be valid UTF-8") from exc
    return key, offset


def _read_header(data: bytes, offset: int, key: str, encoding: int) -> FrameHeader:
    obs_seq, t_capture_ns, width, height = _TRAILER.unpack_from(data, offset)
    if width == 0 or height == 0:
        raise ValueError("frame dimensions must be positive")
    return FrameHeader(
        key=key,
        obs_seq=obs_seq,
        t_capture_ns=t_capture_ns,
        width=width,
        height=height,
        encoding=encoding,
    )
