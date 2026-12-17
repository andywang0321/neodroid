"""The validated ``[datasets]`` configuration section."""

from __future__ import annotations

from dataclasses import dataclass

from .config_toml import is_int, is_positive_finite

#: Default record-resolution of the frames written to a dataset (HD 720p).
DEFAULT_RECORD_WIDTH = 1280
DEFAULT_RECORD_HEIGHT = 720


@dataclass(frozen=True)
class DatasetsConfig:
    """``[datasets]``: storage root, the dataset HTTP service, and space guards."""

    root: str = "~/neodroid-datasets"
    host: str = "0.0.0.0"
    port: int = 9091
    min_free_gb: float = 10.0
    abort_free_gb: float = 2.0


def datasets_problems(datasets: object) -> list[str]:
    """Return every reason the ``[datasets]`` table is invalid; empty means valid."""
    if not isinstance(datasets, DatasetsConfig):
        return ["datasets must be a [datasets] table"]
    problems: list[str] = []
    if not isinstance(datasets.root, str) or not datasets.root.strip():
        problems.append("datasets.root must be a non-empty string")
    if not isinstance(datasets.host, str) or not datasets.host:
        problems.append("datasets.host must be a non-empty string")
    if not is_int(datasets.port) or not 0 <= datasets.port <= 65535:
        problems.append("datasets.port must be an integer in 0..65535")
    for name in ("min_free_gb", "abort_free_gb"):
        value = getattr(datasets, name)
        if not is_positive_finite(value):
            problems.append(f"datasets.{name} must be finite and positive")
    if (
        is_positive_finite(datasets.min_free_gb)
        and is_positive_finite(datasets.abort_free_gb)
        and datasets.abort_free_gb > datasets.min_free_gb
    ):
        problems.append("datasets.abort_free_gb must not exceed datasets.min_free_gb")
    return problems
