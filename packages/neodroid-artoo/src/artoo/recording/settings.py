"""Recorder settings: the station config and manifest in the form a recorder needs.

The recorder is built from ``[datasets]`` plus the facts the writer needs at
``open_dataset`` time: fps, the manifest camera keys and their record-resolution
shapes (height, width), and a provenance block the sidecar echoes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from neodroid_protocol import API_VERSION

from .. import __version__
from ..config import StationConfig
from ..datasets_config import DatasetsConfig

if TYPE_CHECKING:
    from .recorder import Recorder


@dataclass(frozen=True)
class RecorderConfig:
    """Everything a per-session :class:`artoo.recording.recorder.Recorder` needs."""

    datasets: DatasetsConfig
    fps: float = 15.0
    camera_keys: tuple[str, ...] = ()
    #: Manifest camera key -> (height, width) in pixels, matching frame shape[:2].
    camera_shapes: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)


def recorder_config(config: StationConfig, manifest: Mapping[str, Any]) -> RecorderConfig:
    """Build the recorder settings from the station config and its wire manifest."""
    cameras = config.cameras
    keys = tuple(manifest.get("cameras", ())) or tuple(cameras)
    shapes = {key: (cameras[key].record_height, cameras[key].record_width) for key in keys}
    return RecorderConfig(
        datasets=config.datasets,
        fps=config.server.rate_hz,
        camera_keys=keys,
        camera_shapes=shapes,
        provenance=recording_provenance(config, manifest),
    )


def recording_provenance(config: StationConfig, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The provenance block the writer echoes into every dataset episode sidecar."""
    canonical = json.dumps(manifest, sort_keys=True, default=str).encode("utf-8")
    cameras = {
        key: {
            "serial": camera.serial,
            "backend": camera.backend,
            "record_width": camera.record_width,
            "record_height": camera.record_height,
        }
        for key, camera in config.cameras.items()
    }
    return {
        "station": manifest.get("station"),
        "robot_type": manifest.get("station", "panda"),
        "artoo_version": __version__,
        "protocol_version": API_VERSION,
        "build": dict(manifest.get("build", {})),
        "config_hash": hashlib.sha256(canonical).hexdigest(),
        "fps": config.server.rate_hz,
        "cameras": cameras,
    }


def recorder_factory(config: StationConfig, manifest: Mapping[str, Any]) -> Callable[[], Recorder]:
    """A factory for a fresh per-session recorder over the station's datasets config."""
    from .recorder import Recorder

    settings = recorder_config(config, manifest)
    return lambda: Recorder(settings)
