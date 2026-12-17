"""LeRobot dataset format v2.1 writer built on pyarrow and PyAV.

Layout (one episode per chunk shard, ``chunks_size`` 1000)::

    meta/info.json, meta/stats.json, meta/tasks.jsonl,
    meta/episodes.jsonl, meta/episodes_stats.jsonl,
    data/chunk-000/episode_000000.parquet,
    videos/chunk-000/<camera>/episode_000000.mp4

Reopening appends: JSONL metadata grows by one line per episode and metadata
files are rewritten atomically.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .frames import fps_number
from .media import encode_video
from .staging import _Episode, _StagedWriter, _write_json, _write_text
from .stats import serialize_stats
from .table import data_table, write_parquet
from .writers import WriterError

CHUNKS_SIZE = 1000
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def _chunk(episode_index: int) -> int:
    return episode_index // CHUNKS_SIZE


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append_jsonl(path: Path, item: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text() if path.is_file() else ""
    line = json.dumps(item, ensure_ascii=False) + "\n"
    _write_text(path, existing + line)


class V21Writer(_StagedWriter):
    """Writes the LeRobot v2.1 tree: JSONL metadata plus per-episode parquet and MP4 shards."""

    quantiles = False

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
            fmt="v2.1",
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
        episodes = _read_jsonl(self.directory / "meta" / "episodes.jsonl")
        if len(episodes) != self._total_episodes:
            message = f"dataset '{self.name}' has {len(episodes)} episode records, metadata says {self._total_episodes}"
            raise WriterError(message)
        self._load_stats()

    def _load_tasks(self) -> None:
        self.tasks = {}
        self._task_indices = {}
        for item in _read_jsonl(self.directory / "meta" / "tasks.jsonl"):
            index = int(item["task_index"])
            task = str(item["task"])
            self.tasks[index] = task
            self._task_indices[task] = index

    def _save_tasks(self) -> None:
        lines = [
            json.dumps({"task_index": index, "task": self.tasks[index]}, ensure_ascii=False)
            for index in sorted(self.tasks)
        ]
        _write_text(self.directory / "meta" / "tasks.jsonl", "\n".join(lines) + ("\n" if lines else ""))

    def _write_info(self) -> None:
        info = {
            "codebase_version": "v2.1",
            "robot_type": str(self.provenance.get("robot_type") or "panda"),
            "total_episodes": self._total_episodes,
            "total_frames": self._total_frames,
            "total_tasks": len(self.tasks),
            "total_videos": self._total_episodes * len(self.layout),
            "total_chunks": _chunk(self._total_episodes - 1) + 1 if self._total_episodes else 0,
            "chunks_size": CHUNKS_SIZE,
            "fps": fps_number(self.fps),
            "splits": {"train": f"0:{self._total_episodes}"} if self._total_episodes else {},
            "data_path": DATA_PATH,
            "video_path": VIDEO_PATH,
            "features": self.features,
        }
        _write_json(self.directory / "meta" / "info.json", info)

    def _write_episode_table(self, episode: _Episode, columns: Mapping[str, np.ndarray]) -> None:
        path = self.directory / DATA_PATH.format(episode_chunk=_chunk(episode.index), episode_index=episode.index)
        write_parquet(path, data_table(columns, self.features))

    def _write_episode_videos(self, episode: _Episode, videos: Mapping[str, Sequence[np.ndarray]]) -> None:
        chunk = _chunk(episode.index)
        for key, frames in videos.items():
            path = self.directory / VIDEO_PATH.format(episode_chunk=chunk, video_key=key, episode_index=episode.index)
            encode_video(path, frames, self.fps)

    def _write_episode_metadata(self, episode: _Episode, stats: Mapping[str, Mapping[str, np.ndarray]]) -> None:
        meta = self.directory / "meta"
        record = {"episode_index": episode.index, "tasks": [episode.task], "length": len(episode.frames)}
        _append_jsonl(meta / "episodes.jsonl", record)
        episode_stats = {"episode_index": episode.index, "stats": serialize_stats(stats, quantiles=False)}
        _append_jsonl(meta / "episodes_stats.jsonl", episode_stats)
