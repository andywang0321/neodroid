"""``meta/neodroid`` sidecar: dataset provenance and per-episode, per-frame diagnostics.

The sidecar sits inside the unmodified LeRobot tree and never affects what the
LeRobot loaders read. It records the provenance passed to ``open_dataset`` and
the raw per-tick facts a training run may want to audit later (timing, incoming
action mode and raw action, warnings, the commanded joint target).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .frames import EpisodeFrame, dataset_key, lookup

SIDECAR_DIR = "meta/neodroid"


def now_utc() -> str:
    """Current UTC time as ISO-8601 (the writers are the clock boundary)."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def frame_diagnostic(frame: EpisodeFrame) -> dict[str, Any]:
    """The sidecar record for one tick: timing, warnings and the raw incoming action."""
    target = lookup(frame.observation, "joint_target")
    return {
        "tick": int(frame.tick),
        "t_capture_ns": int(frame.t_capture_ns),
        "t_apply_ns": int(frame.t_apply_ns),
        "dt_ns": int(frame.t_apply_ns - frame.t_capture_ns),
        "action_mode": str(frame.action_mode),
        "raw_action": [float(value) for value in frame.raw_action],
        "warnings": [str(warning) for warning in frame.warnings],
        "joint_target": None if target is None else [float(value) for value in target],
    }


def provenance_document(
    *,
    name: str,
    fmt: str,
    fps: float,
    camera_keys: Sequence[str],
    camera_shapes: Mapping[str, tuple[int, int]],
    provenance: Mapping[str, Any],
    created_at: str,
) -> dict[str, Any]:
    """The dataset-level sidecar document: what was recorded, with which settings."""
    names = [dataset_key(key) for key in camera_keys]
    shapes = {}
    for name_key in names:
        shape = lookup(camera_shapes, name_key)
        if shape is not None:
            shapes[name_key] = [int(shape[0]), int(shape[1])]
    return {
        "dataset": name,
        "format": fmt,
        "created_at": created_at,
        "fps": fps,
        "camera_keys": names,
        "camera_shapes": shapes,
        "provenance": dict(provenance),
    }


def write_provenance(
    directory: Path,
    *,
    name: str,
    fmt: str,
    fps: float,
    camera_keys: Sequence[str],
    camera_shapes: Mapping[str, tuple[int, int]],
    provenance: Mapping[str, Any],
    created_at: str,
) -> Path:
    """Write ``meta/neodroid/provenance.json`` at dataset creation."""
    path = directory / SIDECAR_DIR / "provenance.json"
    document = provenance_document(
        name=name,
        fmt=fmt,
        fps=fps,
        camera_keys=camera_keys,
        camera_shapes=camera_shapes,
        provenance=provenance,
        created_at=created_at,
    )
    _write_json(path, document)
    return path


def episode_document(
    *,
    name: str,
    fmt: str,
    episode_index: int,
    task: str,
    success: float,
    frames: Sequence[EpisodeFrame],
    created_at: str,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """The per-episode sidecar document: episode facts and one diagnostic per tick."""
    return {
        "dataset": name,
        "format": fmt,
        "episode_index": episode_index,
        "task": task,
        "success": success,
        "frames": len(frames),
        "created_at": created_at,
        "provenance": dict(provenance),
        "diagnostics": [frame_diagnostic(frame) for frame in frames],
    }


def episode_sidecar_path(directory: Path, episode_index: int) -> Path:
    """Where the sidecar for ``episode_index`` lives inside a dataset directory."""
    return directory / SIDECAR_DIR / f"episode_{episode_index:06d}.json"


def write_episode_sidecar(directory: Path, document: Mapping[str, Any]) -> Path:
    """Write the sidecar JSON for the episode named by ``document['episode_index']``."""
    path = episode_sidecar_path(directory, int(document["episode_index"]))
    _write_json(path, document)
    return path
