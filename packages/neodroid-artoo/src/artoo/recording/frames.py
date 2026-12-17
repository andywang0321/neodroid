"""Frames, feature definitions and column building for the LeRobot writers.

Feature names follow openpi's DROID converter: there is no ``observation.``
prefix in a dataset. Camera keys are accepted in either the station manifest
form (``observation/wrist_image_left``) or the stripped dataset form, and the
dataset always stores the stripped name.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

OBSERVATION_FEATURES = ("joint_position", "joint_velocity", "gripper_position")
NUMERIC_FEATURES = (*OBSERVATION_FEATURES, "actions", "success")
STANDARD_FEATURES = ("timestamp", "frame_index", "episode_index", "index", "task_index")
JOINT_COUNT = 7
ACTION_SIZE = 8  # 7 normalized joint velocities plus the gripper position
PREFIXES = ("observation/", "observation.")

#: What the H.264 encoder in :mod:`artoo.recording.media` writes; mirrored in info.json.
VIDEO_CODEC = "h264"
VIDEO_PIX_FMT = "yuv420p"
VIDEO_GOP = 2
VIDEO_CRF = 23


@dataclass(frozen=True)
class EpisodeFrame:
    """One recorded tick: the observation the client saw and the action that followed."""

    observation: Mapping[str, np.ndarray]
    action: np.ndarray
    images: Mapping[str, np.ndarray]
    tick: int
    t_capture_ns: int
    t_apply_ns: int
    action_mode: str
    raw_action: tuple[float, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class EpisodeResult:
    """What one committed episode added to the dataset."""

    episode_index: int
    frames: int
    success: float
    total_episodes: int
    total_frames: int


@dataclass(frozen=True)
class ColumnContext:
    """The per-episode values the standard LeRobot columns need."""

    fps: float
    episode_index: int
    task_index: int
    first_index: int
    success: float


def dataset_key(key: str) -> str:
    """Strip an ``observation/`` or ``observation.`` prefix from a feature key."""
    for prefix in PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def lookup(mapping: Mapping[str, Any], key: str) -> Any:
    """Find ``key`` in a frame mapping, tolerating the station's observation prefix."""
    for candidate in (key, f"observation/{key}", f"observation.{key}"):
        if candidate in mapping:
            return mapping[candidate]
    return None


def camera_layout(
    camera_keys: Sequence[str], camera_shapes: Mapping[str, tuple[int, int]]
) -> dict[str, tuple[int, int]]:
    """Normalized camera name -> (height, width), in the caller's order."""
    if isinstance(camera_keys, (str, bytes)):
        raise ValueError("camera_keys must be a sequence of camera names")
    layout: dict[str, tuple[int, int]] = {}
    for key in camera_keys:
        name = dataset_key(key)
        if name in layout:
            raise ValueError(f"duplicate camera key {key!r}")
        if name in NUMERIC_FEATURES or name in STANDARD_FEATURES:
            raise ValueError(f"camera key {key!r} collides with a dataset feature name")
        shape = lookup(camera_shapes, name)
        if not isinstance(shape, (tuple, list)) or len(shape) != 2:
            raise ValueError(f"camera_shapes must give (height, width) for camera {key!r}")
        height, width = int(shape[0]), int(shape[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"camera {key!r} shape must be positive, got {(height, width)}")
        if height % 2 or width % 2:
            raise ValueError(f"camera {key!r} shape {(height, width)} must be even for yuv420p H.264")
        layout[name] = (height, width)
    return layout


def fps_number(fps: float) -> int | float:
    """``fps`` as written to metadata: an int when integral, else the float."""
    return int(fps) if float(fps).is_integer() else float(fps)


def video_info(fps: float, height: int, width: int) -> dict[str, Any]:
    """The per-feature video ``info`` block the LeRobot metadata readers expect."""
    return {
        "video.height": height,
        "video.width": width,
        "video.codec": VIDEO_CODEC,
        "video.pix_fmt": VIDEO_PIX_FMT,
        "video.fps": fps_number(fps),
        "video.channels": 3,
        "has_audio": False,
        "video.g": VIDEO_GOP,
        "video.crf": VIDEO_CRF,
        "is_depth_map": False,
    }


def _numeric_spec(dtype: str, shape: tuple[int, ...], names: list[str]) -> dict[str, Any]:
    return {"dtype": dtype, "shape": list(shape), "names": names}


def features_for(
    camera_keys: Sequence[str], camera_shapes: Mapping[str, tuple[int, int]], fps: float
) -> dict[str, dict[str, Any]]:
    """The full LeRobot feature schema for one dataset, standard columns included."""
    layout = camera_layout(camera_keys, camera_shapes)
    features: dict[str, dict[str, Any]] = {}
    for key, (height, width) in layout.items():
        features[key] = {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channels"],
            "info": video_info(fps, height, width),
        }
    joint_positions = [f"joint_position_{i}" for i in range(1, JOINT_COUNT + 1)]
    joint_velocities = [f"joint_velocity_{i}" for i in range(1, JOINT_COUNT + 1)]
    features["joint_position"] = _numeric_spec("float32", (JOINT_COUNT,), joint_positions)
    features["joint_velocity"] = _numeric_spec("float32", (JOINT_COUNT,), joint_velocities)
    features["gripper_position"] = _numeric_spec("float32", (1,), ["gripper_position"])
    features["actions"] = _numeric_spec("float32", (ACTION_SIZE,), [*joint_velocities, "gripper_position"])
    features["success"] = _numeric_spec("float32", (1,), ["success"])
    dtypes = ("float32", "int64", "int64", "int64", "int64")
    for name, dtype in zip(STANDARD_FEATURES, dtypes, strict=True):
        features[name] = {"dtype": dtype, "shape": [1], "names": None}
    return features


def feature_difference(
    existing: Mapping[str, Mapping[str, Any]], expected: Mapping[str, Mapping[str, Any]]
) -> str | None:
    """The first difference between stored and expected feature schemas, or None."""
    for name in sorted(set(expected) | set(existing)):
        if name not in existing:
            return f"missing feature {name!r}"
        if name not in expected:
            return f"unexpected feature {name!r}"
        old, new = existing[name], expected[name]
        old_shape = tuple(int(dim) for dim in old.get("shape", ()))
        new_shape = tuple(int(dim) for dim in new.get("shape", ()))
        if old.get("dtype") != new.get("dtype") or old_shape != new_shape:
            return f"feature {name!r} is {old.get('dtype')}{old_shape}, expected {new.get('dtype')}{new_shape}"
    return None


def _array_problem(label: str, value: Any, shape: tuple[int, ...]) -> str | None:
    if not isinstance(value, np.ndarray):
        return f"{label} must be a numpy array"
    if value.shape != shape:
        return f"{label} must have shape {shape}, got {value.shape}"
    if not np.issubdtype(value.dtype, np.number):
        return f"{label} must be numeric, got dtype {value.dtype}"
    if not bool(np.all(np.isfinite(value))):
        return f"{label} must be finite"
    return None


def _observation_problems(observation: Any, layout: Mapping[str, tuple[int, int]]) -> list[str]:
    if not isinstance(observation, Mapping):
        return ["observation must be a mapping"]
    problems: list[str] = []
    wanted = (("joint_position", JOINT_COUNT), ("joint_velocity", JOINT_COUNT), ("gripper_position", 1))
    for name, size in wanted:
        problem = _array_problem(f"observation[{name!r}]", lookup(observation, name), (size,))
        if problem:
            problems.append(problem)
    target = lookup(observation, "joint_target")
    if target is not None:
        problem = _array_problem("observation['joint_target']", target, (JOINT_COUNT,))
        if problem:
            problems.append(problem)
    return problems


def _action_problems(action: Any) -> list[str]:
    problem = _array_problem("action", action, (ACTION_SIZE,))
    return [problem] if problem else []


def _image_problems(images: Any, layout: Mapping[str, tuple[int, int]]) -> list[str]:
    if not isinstance(images, Mapping):
        return ["images must be a mapping"]
    problems: list[str] = []
    for key, (height, width) in layout.items():
        value = lookup(images, key)
        if not isinstance(value, np.ndarray):
            problems.append(f"images[{key!r}] must be a numpy array")
        elif value.dtype != np.uint8 or value.shape != (height, width, 3):
            problems.append(f"images[{key!r}] must be uint8 {(height, width, 3)}, got {value.dtype} {value.shape}")
    return problems


def _meta_problems(frame: EpisodeFrame) -> list[str]:
    problems: list[str] = []
    for name in ("tick", "t_capture_ns", "t_apply_ns"):
        value = getattr(frame, name)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            problems.append(f"{name} must be an integer")
    if not isinstance(frame.action_mode, str) or not frame.action_mode:
        problems.append("action_mode must be a non-empty string")
    raw = frame.raw_action
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        problems.append("raw_action must be a sequence of numbers")
    elif any(
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(float(value))
        for value in raw
    ):
        problems.append("raw_action must contain finite numbers")
    warnings = frame.warnings
    if (
        isinstance(warnings, (str, bytes))
        or not isinstance(warnings, Sequence)
        or any(not isinstance(warning, str) for warning in warnings)
    ):
        problems.append("warnings must be a sequence of strings")
    return problems


def frame_problem(frame: object, layout: Mapping[str, tuple[int, int]]) -> str | None:
    """Why ``frame`` cannot be recorded, or None when it is a valid tick."""
    if not isinstance(frame, EpisodeFrame):
        return f"frame must be an EpisodeFrame, got {type(frame).__name__}"
    problems = _observation_problems(frame.observation, layout)
    problems += _action_problems(frame.action)
    problems += _image_problems(frame.images, layout)
    problems += _meta_problems(frame)
    return "; ".join(problems) if problems else None


def episode_columns(frames: Sequence[EpisodeFrame], context: ColumnContext) -> dict[str, np.ndarray]:
    """LeRobot data columns for one episode: numeric features plus standard columns."""
    count = len(frames)
    columns: dict[str, np.ndarray] = {}
    for name, width in (("joint_position", JOINT_COUNT), ("joint_velocity", JOINT_COUNT), ("gripper_position", 1)):
        values = [np.asarray(lookup(frame.observation, name), dtype=np.float32).reshape(width) for frame in frames]
        columns[name] = np.stack(values) if count else np.empty((0, width), dtype=np.float32)
    actions = [np.asarray(frame.action, dtype=np.float32).reshape(ACTION_SIZE) for frame in frames]
    columns["actions"] = np.stack(actions) if count else np.empty((0, ACTION_SIZE), dtype=np.float32)
    columns["success"] = np.full(count, context.success, dtype=np.float32)
    columns["timestamp"] = (np.arange(count, dtype=np.float64) / context.fps).astype(np.float32)
    columns["frame_index"] = np.arange(count, dtype=np.int64)
    columns["episode_index"] = np.full(count, context.episode_index, dtype=np.int64)
    columns["index"] = np.arange(context.first_index, context.first_index + count, dtype=np.int64)
    columns["task_index"] = np.full(count, context.task_index, dtype=np.int64)
    return columns


def episode_images(
    frames: Sequence[EpisodeFrame], layout: Mapping[str, tuple[int, int]]
) -> dict[str, list[np.ndarray]]:
    """Camera key -> the episode's RGB frames, in tick order."""
    return {key: [lookup(frame.images, key) for frame in frames] for key in layout}
