"""In-memory episode staging shared by the LeRobot format writers.

Subclasses own the on-disk layout and metadata; this module validates frames,
buffers them, and runs the commit order: data table, videos, task table,
episode metadata, stats, info, sidecar. Half-written episodes are not possible
on discard because nothing is written before ``finish_episode``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .frames import (
    ColumnContext,
    EpisodeFrame,
    EpisodeResult,
    camera_layout,
    episode_columns,
    episode_images,
    feature_difference,
    features_for,
    frame_problem,
)
from .sidecar import episode_document, now_utc, write_episode_sidecar, write_provenance
from .stats import aggregate_stats, episode_stats, serialize_stats, stats_from_json
from .writers import WriterError


def _write_json(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


@dataclass
class _Episode:
    """The episode being buffered: identity, task, and the frames added so far."""

    index: int
    task: str
    task_index: int
    created_at: str
    frames: list[EpisodeFrame] = field(default_factory=list)


class _StagedWriter:
    """Shared in-memory episode staging and commit order; subclasses own the layout."""

    quantiles = False

    def __init__(
        self,
        directory: Path,
        *,
        name: str,
        fmt: str,
        fps: float,
        camera_keys: Sequence[str],
        camera_shapes: Mapping[str, tuple[int, int]],
        provenance: Mapping[str, Any],
    ) -> None:
        self.directory = Path(directory)
        self.name = name
        self.format = fmt
        self.fps = float(fps)
        self.layout = camera_layout(camera_keys, camera_shapes)
        self.features = features_for(camera_keys, camera_shapes, self.fps)
        self.provenance = dict(provenance)
        self.tasks: dict[int, str] = {}
        self._task_indices: dict[str, int] = {}
        self._total_episodes = 0
        self._total_frames = 0
        self._stats: dict[str, dict[str, np.ndarray]] | None = None
        self._episode: _Episode | None = None
        self._closed = False

    # -- hooks the format writers implement --------------------------------
    def _write_info(self) -> None:
        raise NotImplementedError

    def _save_tasks(self) -> None:
        raise NotImplementedError

    def _write_episode_table(self, episode: _Episode, columns: Mapping[str, np.ndarray]) -> None:
        raise NotImplementedError

    def _write_episode_videos(self, episode: _Episode, videos: Mapping[str, Sequence[np.ndarray]]) -> None:
        raise NotImplementedError

    def _write_episode_metadata(self, episode: _Episode, stats: Mapping[str, Mapping[str, np.ndarray]]) -> None:
        raise NotImplementedError

    # -- shared helpers ----------------------------------------------------
    def _create_dataset(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._write_info()
        write_provenance(
            self.directory,
            name=self.name,
            fmt=self.format,
            fps=self.fps,
            camera_keys=list(self.layout),
            camera_shapes=self.layout,
            provenance=self.provenance,
            created_at=now_utc(),
        )

    def _check_existing(self, info: Mapping[str, Any]) -> None:
        existing = info.get("features", {})
        difference = feature_difference(existing, self.features)
        if difference is not None:
            raise WriterError(f"dataset '{self.name}' does not match the configured cameras: {difference}")
        if list(existing) != list(self.features):
            raise WriterError(f"dataset '{self.name}' has a different feature order; reopen with the same camera order")
        if float(info.get("fps", 0)) != self.fps:
            raise WriterError(f"dataset '{self.name}' has fps {info.get('fps')}, requested {self.fps:g}")

    def _load_stats(self) -> None:
        path = self.directory / "meta" / "stats.json"
        if path.is_file():
            self._stats = stats_from_json(json.loads(path.read_text()))

    def _write_stats(self) -> None:
        if self._stats is not None:
            _write_json(self.directory / "meta" / "stats.json", serialize_stats(self._stats, quantiles=self.quantiles))

    def _write_sidecar(self, episode: _Episode, success: float) -> None:
        document = episode_document(
            name=self.name,
            fmt=self.format,
            episode_index=episode.index,
            task=episode.task,
            success=success,
            frames=episode.frames,
            created_at=episode.created_at,
            provenance=self.provenance,
        )
        write_episode_sidecar(self.directory, document)

    # -- the DatasetWriter contract ----------------------------------------
    def begin_episode(self, task: str) -> int:
        self._require_open()
        if self._episode is not None:
            raise WriterError("an episode is already in progress")
        if not isinstance(task, str) or not task.strip():
            raise WriterError("task must be a non-empty string")
        index = self._total_episodes
        task_index = self._task_indices.get(task, len(self.tasks))
        self._episode = _Episode(index=index, task=task, task_index=task_index, created_at=now_utc())
        return index

    def add_frame(self, frame: EpisodeFrame) -> None:
        self._require_open()
        if self._episode is None:
            raise WriterError("add_frame called without an active episode")
        problem = frame_problem(frame, self.layout)
        if problem is not None:
            raise WriterError(problem)
        self._episode.frames.append(frame)

    def finish_episode(self, success: bool) -> EpisodeResult:
        self._require_open()
        episode = self._episode
        if episode is None:
            raise WriterError("finish_episode called without an active episode")
        if not isinstance(success, bool):
            raise WriterError("success must be a bool")
        value = 1.0 if success else 0.0
        if not episode.frames:
            self._episode = None
            return self._result(episode, 0, value)
        first_index = self._total_frames
        self._total_episodes += 1
        self._total_frames += len(episode.frames)
        try:
            self._commit(episode, value, first_index)
        except Exception:
            self._total_episodes -= 1
            self._total_frames -= len(episode.frames)
            self._episode = None
            raise
        self._episode = None
        return self._result(episode, len(episode.frames), value)

    def discard_episode(self) -> None:
        self._episode = None

    def close(self) -> None:
        self._episode = None
        self._closed = True

    # -- commit ------------------------------------------------------------
    def _commit(self, episode: _Episode, success: float, first_index: int) -> None:
        context = ColumnContext(
            fps=self.fps,
            episode_index=episode.index,
            task_index=episode.task_index,
            first_index=first_index,
            success=success,
        )
        columns = episode_columns(episode.frames, context)
        videos = episode_images(episode.frames, self.layout)
        stats = episode_stats(columns, videos, self.features, quantiles=self.quantiles)
        self._write_episode_table(episode, columns)
        self._write_episode_videos(episode, videos)
        if episode.task not in self._task_indices:
            self._task_indices[episode.task] = episode.task_index
            self.tasks[episode.task_index] = episode.task
            self._save_tasks()
        self._write_episode_metadata(episode, stats)
        self._stats = aggregate_stats([self._stats, stats], quantiles=self.quantiles)
        self._write_info()
        self._write_stats()
        self._write_sidecar(episode, success)

    def _result(self, episode: _Episode, frames: int, success: float) -> EpisodeResult:
        return EpisodeResult(
            episode_index=episode.index,
            frames=frames,
            success=success,
            total_episodes=self._total_episodes,
            total_frames=self._total_frames,
        )

    def _require_open(self) -> None:
        if self._closed:
            raise WriterError("writer is closed")
