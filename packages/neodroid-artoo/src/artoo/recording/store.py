"""The dataset directory store: safe names, summaries, tasks and deletion.

Datasets are unmodified LeRobot trees under one root (v2.1 or v3.0); the store
only reads their metadata and lists, sizes or deletes them. A name that is not
a single safe path segment is never resolved, so nothing outside the root can
be listed, served or removed.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def is_valid_name(name: object) -> bool:
    """True when ``name`` is one safe dataset directory name (the HTTP name rule)."""
    return isinstance(name, str) and bool(NAME_PATTERN.fullmatch(name))


def root_path(root: str | Path) -> Path:
    """The configured root with ``~`` expanded."""
    return Path(root).expanduser()


def dataset_dir(root: str | Path, name: object) -> Path | None:
    """The resolved dataset directory, or ``None`` if the name is unsafe or absent."""
    if not is_valid_name(name):
        return None
    base = root_path(root).resolve()
    candidate = (base / str(name)).resolve()
    if candidate.parent != base or not candidate.is_dir():
        return None
    return candidate


def read_info(directory: Path) -> dict[str, Any] | None:
    """``meta/info.json`` as a mapping, or ``None`` when it is missing or malformed."""
    try:
        raw = (directory / "meta" / "info.json").read_text(encoding="utf-8")
        info = json.loads(raw)
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) else None


def dataset_format(root: str | Path, name: str) -> str | None:
    """The ``codebase_version`` of an existing dataset ("v2.1" / "v3.0"), when known."""
    if not is_valid_name(name):
        return None
    info = read_info(root_path(root) / name)
    if info is None:
        return None
    version = info.get("codebase_version")
    return version if isinstance(version, str) else None


def read_tasks(meta: Path) -> list[str]:
    """The task strings of a dataset, ordered by task index (v2.1 jsonl or v3.0 parquet)."""
    jsonl = meta / "tasks.jsonl"
    if jsonl.is_file():
        return _tasks_from_jsonl(jsonl)
    parquet = meta / "tasks.parquet"
    if parquet.is_file():
        return _tasks_from_parquet(parquet)
    return []


def read_summary(directory: Path) -> dict[str, Any] | None:
    """The ``GET /datasets`` entry for one dataset directory, or ``None`` if not a dataset."""
    info = read_info(directory)
    if info is None:
        return None
    version = info.get("codebase_version")
    return {
        "name": directory.name,
        "format": version if isinstance(version, str) else "unknown",
        "episodes": _count(info.get("total_episodes")),
        "frames": _count(info.get("total_frames")),
        "tasks": read_tasks(directory / "meta"),
        "size_bytes": dir_size(directory),
    }


def list_datasets(root: str | Path) -> list[dict[str, Any]]:
    """The summaries of every readable dataset under ``root``, ordered by name."""
    base = root_path(root)
    if not base.is_dir():
        return []
    summaries: list[dict[str, Any]] = []
    for entry in sorted(base.iterdir(), key=lambda path: path.name):
        directory = dataset_dir(base, entry.name)
        if directory is None:
            continue
        summary = read_summary(directory)
        if summary is not None:
            summaries.append(summary)
    return summaries


def dir_size(directory: Path) -> int:
    """The total byte size of the regular files below ``directory``."""
    total = 0
    for path in directory.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def delete_dataset(root: str | Path, name: str) -> bool:
    """Remove the dataset directory; ``False`` when the name is unsafe or missing."""
    directory = dataset_dir(root, name)
    if directory is None:
        return False
    shutil.rmtree(directory)
    return True


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _tasks_from_jsonl(path: Path) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows: list[tuple[int, str]] = []
    for position, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, Mapping) or not isinstance(row.get("task"), str):
            continue
        index = row.get("task_index", position)
        rows.append((index if isinstance(index, int) and not isinstance(index, bool) else position, row["task"]))
    return [task for _, task in sorted(rows, key=lambda row: row[0])]


def _tasks_from_parquet(path: Path) -> list[str]:
    """Read the v3.0 tasks table; pyarrow is optional until the writers are installed."""
    try:
        import pyarrow.parquet as parquet
    except ImportError:
        return []
    try:
        table = parquet.read_table(path)
        tasks = [str(task) for task in table.column("task").to_pylist() if task is not None]
        if "task_index" in table.column_names:
            indices = [int(index) for index in table.column("task_index").to_pylist()]
            return [task for _, task in sorted(zip(indices, tasks), key=lambda row: row[0])]
    except Exception:
        return []
    return tasks
