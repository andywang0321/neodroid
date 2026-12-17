"""Minimal LeRobot dataset trees for the store and HTTP service tests."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path


def write_dataset(
    root: Path,
    name: str,
    fmt: str = "v2.1",
    *,
    tasks: Sequence[str] = ("pick up the block",),
    episodes: int = 1,
    frames: int = 3,
    payload_bytes: int = 32,
) -> Path:
    """Create ``root/name`` with the metadata the store reads and one payload file."""
    directory = Path(root) / name
    meta = directory / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    info = {
        "codebase_version": fmt,
        "total_episodes": episodes,
        "total_frames": frames,
        "total_tasks": len(tasks),
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    if fmt == "v2.1":
        rows = [json.dumps({"task_index": index, "task": task}) for index, task in enumerate(tasks)]
        (meta / "tasks.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    data = directory / "data" / "chunk-000"
    data.mkdir(parents=True, exist_ok=True)
    (data / "episode_000000.parquet").write_bytes(b"p" * payload_bytes)
    return directory
