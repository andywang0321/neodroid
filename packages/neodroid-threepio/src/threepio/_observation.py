"""Parse one observation message and its image frames into arrays (contract §4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from neodroid_protocol.codec import decode_frame
from neodroid_protocol.types import Manifest, ValueSpec

from .exceptions import ProtocolError

IMAGE_CHANNELS = 3


@dataclass(frozen=True)
class ImageRef:
    """The station's declaration of one image frame that follows the message."""

    key: str
    width: int
    height: int
    byte_count: int


@dataclass(frozen=True)
class ParsedObservation:
    """The validated text part of an observation, before its binary frames."""

    request_seq: int
    tick: int
    t_capture_ns: int
    dt_ns: int
    prev_action_seq: int
    prev_action_t_apply_ns: int
    values: Mapping[str, Any]
    images: tuple[ImageRef, ...]
    warnings: tuple[str, ...]


def parse_observation(message: Mapping[str, Any], request_seq: int) -> ParsedObservation:
    """Validate the envelope of one ``observation`` message."""
    wire_seq = _int_field(message, "request_seq")
    if wire_seq != request_seq:
        raise ProtocolError(f"observation request_seq {wire_seq} does not answer request {request_seq}")
    data = _mapping_field(message, "data")
    prev_seq, prev_t_apply = _prev_action(data.get("prev_action"))
    return ParsedObservation(
        request_seq=wire_seq,
        tick=_uint_field(data, "tick"),
        t_capture_ns=_uint_field(data, "t_capture_ns"),
        dt_ns=_uint_field(data, "dt_ns"),
        prev_action_seq=prev_seq,
        prev_action_t_apply_ns=prev_t_apply,
        values=_mapping_field(data, "values"),
        images=_parse_images(data.get("images")),
        warnings=_parse_warnings(data.get("warnings")),
    )


def assemble_observation(
    parsed: ParsedObservation,
    frames: Sequence[bytes],
    manifest: Manifest,
) -> dict[str, Any]:
    """Build the obs dict the manifest promises: values, images and diagnostics."""
    observation: dict[str, Any] = {}
    observation.update(_value_arrays(parsed.values, manifest))
    observation.update(_image_arrays(parsed.images, frames, manifest, parsed.request_seq))
    observation.update(_diagnostics(parsed))
    return observation


def _prev_action(raw: Any) -> tuple[int, int]:
    if raw is None:
        return -1, -1
    if not isinstance(raw, Mapping):
        raise ProtocolError("observation prev_action must be null or an object")
    return _uint_field(raw, "seq"), _uint_field(raw, "t_apply_ns")


def _parse_images(raw: Any) -> tuple[ImageRef, ...]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ProtocolError("observation images must be an array")
    images = tuple(_parse_image(entry) for entry in raw)
    keys = [image.key for image in images]
    if len(set(keys)) != len(keys):
        raise ProtocolError("observation images must have unique keys")
    return images


def _parse_image(raw: Any) -> ImageRef:
    if not isinstance(raw, Mapping):
        raise ProtocolError("observation image entry must be an object")
    key = _string_field(raw, "key")
    width = _uint_field(raw, "width")
    height = _uint_field(raw, "height")
    if width < 1 or height < 1:
        raise ProtocolError(f"image {key!r} dimensions must be positive")
    if _string_field(raw, "encoding") != "rgb8":
        raise ProtocolError(f"image {key!r} must be rgb8")
    byte_count = _uint_field(raw, "bytes")
    if byte_count != width * height * IMAGE_CHANNELS:
        raise ProtocolError(f"image {key!r} byte count must equal width * height * 3")
    _uint_field(raw, "t_capture_ns")
    return ImageRef(key=key, width=width, height=height, byte_count=byte_count)


def _parse_warnings(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ProtocolError("observation warnings must be an array")
    for code in raw:
        if not isinstance(code, str):
            raise ProtocolError("observation warning codes must be strings")
    return tuple(raw)


def _value_arrays(values: Mapping[str, Any], manifest: Manifest) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for key, value in values.items():
        spec = manifest.observations.get(key)
        if spec is None:
            raise ProtocolError(f"observation message carries undeclared key {key!r}")
        arrays[key] = _as_array(key, value, spec)
    missing = sorted(set(manifest.observations) - set(values))
    if missing:
        raise ProtocolError(f"observation message is missing declared keys {missing}")
    return arrays


def _as_array(key: str, raw: Any, spec: ValueSpec) -> np.ndarray:
    try:
        array = np.asarray(raw, dtype=np.dtype(spec.dtype))
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"observation {key!r} does not match dtype {spec.dtype}: {exc}") from exc
    if array.shape != spec.shape:
        raise ProtocolError(f"observation {key!r} has shape {array.shape}, manifest declares {spec.shape}")
    if array.dtype.kind == "f" and not bool(np.isfinite(array).all()):
        raise ProtocolError(f"observation {key!r} contains a non-finite value")
    return array


def _image_arrays(
    images: Sequence[ImageRef],
    frames: Sequence[bytes],
    manifest: Manifest,
    request_seq: int,
) -> dict[str, np.ndarray]:
    if len(images) != len(frames):
        raise ProtocolError(f"observation declares {len(images)} images but sent {len(frames)} frames")
    arrays: dict[str, np.ndarray] = {}
    for image, frame in zip(images, frames):
        camera = manifest.cameras.get(image.key)
        if camera is None:
            raise ProtocolError(f"observation sends undeclared image {image.key!r}")
        if (camera.width, camera.height) != (image.width, image.height):
            raise ProtocolError(f"image {image.key!r} does not match the manifest dimensions")
        arrays[image.key] = _decode_image(image, frame, request_seq)
    return arrays


def _decode_image(image: ImageRef, frame: bytes, request_seq: int) -> np.ndarray:
    try:
        header, payload = decode_frame(frame)
    except ValueError as exc:
        raise ProtocolError(f"invalid image frame for {image.key!r}: {exc}") from exc
    if header.key != image.key:
        raise ProtocolError(f"image frame key {header.key!r} does not match {image.key!r}")
    if header.obs_seq != request_seq:
        raise ProtocolError(f"image frame seq {header.obs_seq} does not answer request {request_seq}")
    if (header.width, header.height) != (image.width, image.height):
        raise ProtocolError(f"image frame dimensions do not match the message for {image.key!r}")
    return np.frombuffer(payload, dtype=np.uint8).reshape(image.height, image.width, IMAGE_CHANNELS).copy()


def _diagnostics(parsed: ParsedObservation) -> dict[str, int]:
    return {
        "neodroid/tick": parsed.tick,
        "neodroid/t_capture_ns": parsed.t_capture_ns,
        "neodroid/dt_ns": parsed.dt_ns,
        "neodroid/request_seq": parsed.request_seq,
        "neodroid/prev_action_seq": parsed.prev_action_seq,
        "neodroid/prev_action_t_apply_ns": parsed.prev_action_t_apply_ns,
    }


def _mapping_field(message: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = message.get(key)
    if not isinstance(value, Mapping):
        raise ProtocolError(f"message field {key!r} must be an object")
    return value


def _int_field(message: Mapping[str, Any], key: str) -> int:
    value = message.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError(f"field {key!r} must be an integer")
    return value


def _uint_field(message: Mapping[str, Any], key: str) -> int:
    value = _int_field(message, key)
    if value < 0:
        raise ProtocolError(f"field {key!r} must be non-negative")
    return value


def _string_field(message: Mapping[str, Any], key: str) -> str:
    value = message.get(key)
    if not isinstance(value, str):
        raise ProtocolError(f"field {key!r} must be a string")
    return value
