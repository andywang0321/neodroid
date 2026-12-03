"""Parse the welcome manifest and apply the client-side checks (contract §5)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from neodroid_protocol.manifest import manifest_from_dict, validate_manifest
from neodroid_protocol.types import Manifest, is_compatible_version

from .exceptions import ProtocolError

ACTION_SIZE = 8
CLIENT_DIAGNOSTICS = (
    "neodroid/tick",
    "neodroid/t_capture_ns",
    "neodroid/dt_ns",
    "neodroid/request_seq",
    "neodroid/prev_action_seq",
    "neodroid/prev_action_t_apply_ns",
)


def parse_manifest(data: Mapping[str, Any]) -> Manifest:
    """Parse a manifest object and reject what the client cannot serve."""
    try:
        manifest = manifest_from_dict(data)
    except ValueError as exc:
        raise ProtocolError(f"invalid manifest: {exc}") from exc
    problems = validate_manifest(manifest) + _client_problems(manifest)
    if problems:
        raise ProtocolError("invalid manifest: " + "; ".join(problems))
    return manifest


def manifest_from_welcome(message: Mapping[str, Any]) -> Manifest:
    """Extract and validate the manifest from a ``welcome`` message (contract §4)."""
    if message.get("type") != "welcome":
        raise ProtocolError("handshake reply is not a welcome message")
    version = message.get("api_version")
    if not isinstance(version, str) or not is_compatible_version(version):
        raise ProtocolError(f"unsupported station api_version {version!r}")
    raw = message.get("manifest")
    if not isinstance(raw, Mapping):
        raise ProtocolError("welcome message has no manifest object")
    manifest = parse_manifest(raw)
    if not is_compatible_version(manifest.api_version):
        raise ProtocolError(f"unsupported manifest api_version {manifest.api_version!r}")
    return manifest


def _client_problems(manifest: Manifest) -> list[str]:
    problems: list[str] = []
    if manifest.action.shape != (ACTION_SIZE,):
        problems.append(f"action shape must be ({ACTION_SIZE},), got {manifest.action.shape}")
    problems += _diagnostic_problems(manifest)
    problems += _camera_problems(manifest)
    return problems


def _diagnostic_problems(manifest: Manifest) -> list[str]:
    problems: list[str] = []
    for key in CLIENT_DIAGNOSTICS:
        spec = manifest.diagnostics.get(key)
        if spec is None:
            problems.append(f"missing diagnostic {key!r}")
        elif spec.shape != ():
            problems.append(f"diagnostic {key!r} must be a scalar, got shape {spec.shape}")
        elif spec.dtype != "int64":
            problems.append(f"diagnostic {key!r} must be int64, got {spec.dtype}")
    return problems


def _camera_problems(manifest: Manifest) -> list[str]:
    problems: list[str] = []
    for key, camera in manifest.cameras.items():
        if not _positive_int(camera.width):
            problems.append(f"camera {key!r} width must be a positive integer")
        if not _positive_int(camera.height):
            problems.append(f"camera {key!r} height must be a positive integer")
    return problems


def _positive_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value > 0
