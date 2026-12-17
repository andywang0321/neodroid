"""Dataset writer interface and the ``open_dataset`` factory.

The writers own the on-disk LeRobot dataset tree; the recorder owns one
``DatasetWriter`` per episode. ``open_dataset`` opens an existing dataset
(format and feature schema must match) or creates an empty one. Episode data
stays in memory until ``finish_episode`` commits it, so ``discard_episode``
leaves every file as it was. Finishing an episode with no frames commits
nothing and returns an ``EpisodeResult`` with ``frames == 0``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .frames import EpisodeFrame, EpisodeResult, camera_layout, features_for

FORMATS = ("v2.1", "v3.0")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

__all__ = [
    "DatasetWriter",
    "EpisodeFrame",
    "EpisodeResult",
    "FormatMismatchError",
    "UnknownFormatError",
    "WriterError",
    "open_dataset",
]


class WriterError(ValueError):
    """An expected writer failure; the recorder reports it as ``dataset_error``."""


class FormatMismatchError(WriterError):
    """The dataset exists with a different LeRobot format than the one requested."""


class UnknownFormatError(WriterError):
    """The requested format is not one this writer can produce."""


@runtime_checkable
class DatasetWriter(Protocol):
    """The contract between the writers and the recorder."""

    format: str
    name: str

    def begin_episode(self, task: str) -> int: ...
    def add_frame(self, frame: EpisodeFrame) -> None: ...
    def finish_episode(self, success: bool) -> EpisodeResult: ...
    def discard_episode(self) -> None: ...
    def close(self) -> None: ...


def _open_dataset_checks(name: str, fmt: str, fps: float, camera_keys, camera_shapes) -> None:
    if fmt not in FORMATS:
        raise UnknownFormatError(f"unsupported dataset format {fmt!r}; expected one of {', '.join(FORMATS)}")
    if not isinstance(name, str) or not _NAME.match(name):
        raise WriterError(f"invalid dataset name {name!r}")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise WriterError(f"fps must be finite and positive, got {fps!r}")
    try:
        camera_layout(camera_keys, camera_shapes)
        features_for(camera_keys, camera_shapes, float(fps))
    except (TypeError, ValueError) as error:
        raise WriterError(str(error)) from error


def _check_destination(directory: Path, name: str, fmt: str) -> None:
    if directory.exists() and not directory.is_dir():
        raise WriterError(f"dataset path {directory} is not a directory")
    info_path = directory / "meta" / "info.json"
    if info_path.is_file():
        try:
            existing = json.loads(info_path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise WriterError(f"cannot read {info_path}: {error}") from error
        found = existing.get("codebase_version")
        if found != fmt:
            raise FormatMismatchError(f"format mismatch: dataset '{name}' is {found}, requested {fmt}")
    elif directory.exists() and any(directory.iterdir()):
        raise WriterError(f"{directory} is not a LeRobot dataset (missing meta/info.json)")


def open_dataset(
    root: Path,
    name: str,
    fmt: str,
    *,
    fps: float,
    camera_keys: Sequence[str],
    camera_shapes: Mapping[str, tuple[int, int]],
    provenance: Mapping[str, Any],
) -> DatasetWriter:
    """Open ``root/name`` (an existing dataset must match format and cameras) or create it."""
    _open_dataset_checks(name, fmt, fps, camera_keys, camera_shapes)
    directory = Path(root) / name
    _check_destination(directory, name, fmt)
    from .v21 import V21Writer
    from .v30 import V30Writer

    writer_class = V21Writer if fmt == "v2.1" else V30Writer
    return writer_class(
        directory,
        name=name,
        fps=float(fps),
        camera_keys=camera_keys,
        camera_shapes=camera_shapes,
        provenance=provenance,
    )
