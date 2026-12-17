"""LeRobot dataset format v3.0 writer built on pyarrow and PyAV.

One episode per shard, so appending only adds files and rewrites the small
metadata documents::

    meta/info.json, meta/stats.json, meta/tasks.parquet,
    meta/episodes/chunk-000/file-000.parquet,
    data/chunk-000/file-000.parquet,
    videos/<camera>/chunk-000/file-000.mp4

Shard indices are derived from the episode index (``chunk = episode // 1000``,
``file = episode % 1000``); the episode metadata row carries the same indices
and the ``videos/<camera>/from_timestamp`` / ``to_timestamp`` window the loader
uses to decode a frame.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .frames import fps_number
from .media import encode_video
from .staging import _Episode, _StagedWriter, _write_json
from .table import data_table, episode_metadata_table, tasks_table, write_parquet
from .writers import WriterError

CHUNKS_SIZE = 1000
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
EPISODES_PATH = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"


class V30Writer(_StagedWriter):
    """Writes the LeRobot v3.0 tree with one episode per data, video and metadata shard."""

    quantiles = True

    def __init__(
        self,
        directory: Path,
        *,
        name: str,
        fps: float,
        camera_keys: Sequence[str],
        camera_shapes: Mapping[str, tuple[int, int]],
        provenance: Mapping[str, Any],
    ) -> None:
        super().__init__(
            directory,
            name=name,
            fmt="v3.0",
            fps=fps,
            camera_keys=camera_keys,
            camera_shapes=camera_shapes,
            provenance=provenance,
        )
        if (self.directory / "meta" / "info.json").is_file():
            self._load()
        else:
            self._create_dataset()

    def _load(self) -> None:
        info = json.loads((self.directory / "meta" / "info.json").read_text())
        self._check_existing(info)
        self._total_episodes = int(info["total_episodes"])
        self._total_frames = int(info["total_frames"])
        self._load_tasks()
        if self._total_episodes and self._episode_indices() != list(range(self._total_episodes)):
            raise WriterError(f"dataset '{self.name}' has episode metadata that does not match total_episodes")
        self._load_stats()

    def _episode_indices(self) -> list[int]:
        indices: list[int] = []
        for path in sorted((self.directory / "meta" / "episodes").glob("*/*.parquet")):
            table = pq.read_table(path, columns=["episode_index"])
            indices.extend(int(value) for value in table.column("episode_index").to_pylist())
        return sorted(indices)

    def _load_tasks(self) -> None:
        self.tasks = {}
        self._task_indices = {}
        path = self.directory / "meta" / "tasks.parquet"
        if not path.is_file():
            return
        table = pq.read_table(path, columns=["task_index", "task"])
        for index, task in zip(table.column("task_index").to_pylist(), table.column("task").to_pylist(), strict=True):
            self.tasks[int(index)] = str(task)
            self._task_indices[str(task)] = int(index)

    def _save_tasks(self) -> None:
        write_parquet(self.directory / "meta" / "tasks.parquet", tasks_table(self.tasks))

    def _write_info(self) -> None:
        info = {
            "codebase_version": "v3.0",
            "fps": fps_number(self.fps),
            "features": self.features,
            "total_episodes": self._total_episodes,
            "total_frames": self._total_frames,
            "total_tasks": len(self.tasks),
            "chunks_size": CHUNKS_SIZE,
            "data_files_size_in_mb": 100,
            "video_files_size_in_mb": 200,
            "data_path": DATA_PATH,
            "video_path": VIDEO_PATH,
            "robot_type": str(self.provenance.get("robot_type") or "panda"),
            "splits": {"train": f"0:{self._total_episodes}"} if self._total_episodes else {},
        }
        _write_json(self.directory / "meta" / "info.json", info)

    def _write_episode_table(self, episode: _Episode, columns: Mapping[str, np.ndarray]) -> None:
        chunk, file = divmod(episode.index, CHUNKS_SIZE)
        path = self.directory / DATA_PATH.format(chunk_index=chunk, file_index=file)
        write_parquet(path, data_table(columns, self.features))

    def _write_episode_videos(self, episode: _Episode, videos: Mapping[str, Sequence[np.ndarray]]) -> None:
        chunk, file = divmod(episode.index, CHUNKS_SIZE)
        for key, frames in videos.items():
            path = self.directory / VIDEO_PATH.format(video_key=key, chunk_index=chunk, file_index=file)
            encode_video(path, frames, self.fps)

    def _write_episode_metadata(self, episode: _Episode, stats: Mapping[str, Mapping[str, np.ndarray]]) -> None:
        chunk, file = divmod(episode.index, CHUNKS_SIZE)
        path = self.directory / EPISODES_PATH.format(chunk_index=chunk, file_index=file)
        row = self._episode_row(episode, stats, chunk, file)
        write_parquet(path, episode_metadata_table(row, self.features))

    def _episode_row(
        self,
        episode: _Episode,
        stats: Mapping[str, Mapping[str, np.ndarray]],
        chunk: int,
        file: int,
    ) -> dict[str, Any]:
        length = len(episode.frames)
        row: dict[str, Any] = {
            "episode_index": episode.index,
            "tasks": [episode.task],
            "length": length,
            "data/chunk_index": chunk,
            "data/file_index": file,
            "dataset_from_index": self._total_frames - length,
            "dataset_to_index": self._total_frames,
        }
        for key in self.layout:
            row[f"videos/{key}/chunk_index"] = chunk
            row[f"videos/{key}/file_index"] = file
            row[f"videos/{key}/from_timestamp"] = 0.0
            row[f"videos/{key}/to_timestamp"] = length / self.fps
        for feature, values in stats.items():
            for stat, value in values.items():
                row[f"stats/{feature}/{stat}"] = np.asarray(value).tolist()
        return row
