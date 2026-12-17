"""Per-episode and running statistics for the LeRobot writers.

Shapes follow the loaders: vector features get one value per dimension, scalar
``(1,)`` features a length-1 array, and camera/video features per-channel
values of shape ``(3, 1, 1)`` in [0, 1]. The count of a video feature is the
number of frames at full resolution, not the number of sampled pixels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

BASE_KEYS = ("min", "max", "mean", "std", "count")
QUANTILE_KEYS = ("q01", "q10", "q50", "q90", "q99")
QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)


def numeric_stats(values: np.ndarray, *, quantiles: bool) -> dict[str, np.ndarray]:
    """min/max/mean/std/count (and quantiles) over frames, shaped like LeRobot."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    stats: dict[str, np.ndarray] = {
        "min": np.min(array, axis=0),
        "max": np.max(array, axis=0),
        "mean": np.mean(array, axis=0),
        "std": np.std(array, axis=0),
        "count": np.array([array.shape[0]], dtype=np.int64),
    }
    if quantiles:
        for key, q in zip(QUANTILE_KEYS, QUANTILES, strict=True):
            stats[key] = np.quantile(array, q, axis=0)
    return stats


def video_stats(
    frames: Sequence[np.ndarray], *, quantiles: bool = True, max_frames: int = 100, max_pixels: int = 200_000
) -> dict[str, np.ndarray]:
    """Per-channel statistics of RGB frames, sampled like LeRobot and scaled to [0, 1]."""
    count = len(frames)
    height, width = frames[0].shape[:2]
    picks = np.unique(np.linspace(0, count - 1, min(count, max_frames)).round().astype(int))
    stride = max(1, int(np.ceil(np.sqrt(len(picks) * height * width / max_pixels))))
    sample = np.stack([np.asarray(frames[i])[::stride, ::stride] for i in picks]).reshape(-1, 3)
    stats = numeric_stats(sample.astype(np.float64) / 255.0, quantiles=quantiles)
    stats["count"] = np.array([count], dtype=np.int64)
    keys = (*BASE_KEYS, *(QUANTILE_KEYS if quantiles else ()))
    for key in keys:
        if key != "count":
            stats[key] = stats[key].reshape(3, 1, 1)
    return stats


def episode_stats(
    columns: Mapping[str, np.ndarray],
    videos: Mapping[str, Sequence[np.ndarray]],
    features: Mapping[str, Mapping[str, Any]],
    *,
    quantiles: bool,
) -> dict[str, dict[str, np.ndarray]]:
    """Statistics for every feature of one episode: numeric columns and camera videos."""
    stats: dict[str, dict[str, np.ndarray]] = {}
    for name, spec in features.items():
        if spec["dtype"] in ("video", "image"):
            stats[name] = video_stats(videos[name], quantiles=quantiles)
        elif name in columns:
            stats[name] = numeric_stats(columns[name], quantiles=quantiles)
    return stats


def _aggregate_feature(
    old: Mapping[str, np.ndarray], new: Mapping[str, np.ndarray], quantiles: bool
) -> dict[str, np.ndarray]:
    count_old = float(np.asarray(old["count"]).reshape(-1)[0])
    count_new = float(np.asarray(new["count"]).reshape(-1)[0])
    total = count_old + count_new
    old_mean = np.asarray(old["mean"])
    new_mean = np.asarray(new["mean"])
    mean = (old_mean * count_old + new_mean * count_new) / total
    variance = (
        (np.asarray(old["std"]) ** 2 + (old_mean - mean) ** 2) * count_old
        + (np.asarray(new["std"]) ** 2 + (new_mean - mean) ** 2) * count_new
    ) / total
    merged = {
        "min": np.minimum(old["min"], new["min"]),
        "max": np.maximum(old["max"], new["max"]),
        "mean": mean,
        "std": np.sqrt(variance),
        "count": np.array([int(total)], dtype=np.int64),
    }
    if quantiles:
        for key in QUANTILE_KEYS:
            if key in old and key in new:
                pick = np.minimum if key in ("q01", "q10", "q50") else np.maximum
                merged[key] = pick(np.asarray(old[key]), np.asarray(new[key]))
    return merged


def aggregate_stats(
    stats_list: Sequence[Mapping[str, Mapping[str, np.ndarray]] | None], *, quantiles: bool
) -> dict[str, dict[str, np.ndarray]] | None:
    """Merge stats: counts weighted mean/std, min/max envelope, quantile envelopes."""
    present = [stats for stats in stats_list if stats]
    if not present:
        return None
    merged: dict[str, dict[str, np.ndarray]] = {}
    for name, values in present[0].items():
        combined = dict(values)
        for other in present[1:]:
            combined = _aggregate_feature(combined, other[name], quantiles)
        merged[name] = combined
    return merged


def serialize_stats(
    stats: Mapping[str, Mapping[str, np.ndarray]], *, quantiles: bool
) -> dict[str, dict[str, list[Any]]]:
    """JSON-ready stats: numpy arrays become nested lists and counts stay ints."""
    keys = BASE_KEYS + (QUANTILE_KEYS if quantiles else ())
    out: dict[str, dict[str, list[Any]]] = {}
    for feature, values in stats.items():
        out[feature] = {}
        for key in keys:
            if key not in values:
                continue
            array = np.asarray(values[key])
            if key == "count":
                out[feature][key] = array.astype(np.int64).tolist()
            else:
                out[feature][key] = array.astype(np.float64).tolist()
    return out


def stats_from_json(raw: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
    """Numpy stats from a ``meta/stats.json`` document (counts stay integer arrays)."""
    return {
        feature: {
            key: np.asarray(value, dtype=np.int64 if key == "count" else np.float64) for key, value in values.items()
        }
        for feature, values in raw.items()
    }
