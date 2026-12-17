"""Shared fixtures for the recording writer tests: fake frames and dataset helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import av
import numpy as np
from artoo.recording.frames import EpisodeFrame
from artoo.recording.writers import DatasetWriter, open_dataset

H = 48
W = 64
CAMERA_KEYS = ("observation/exterior_image_1_left", "observation/wrist_image_left")
STRIPPED_KEYS = ("exterior_image_1_left", "wrist_image_left")
CAMERA_SHAPES = {key: (H, W) for key in CAMERA_KEYS}
PROVENANCE: dict[str, Any] = {
    "station": "fake",
    "artoo_version": "0.1.0",
    "protocol_version": "2.0",
    "build": {"git": "deadbeef", "dirty": True},
    "config_hash": "abc123",
    "fps": 15,
    "cameras": {CAMERA_KEYS[0]: {"serial": 101, "backend": "fake", "record_width": W, "record_height": H}},
}
FPS = 15.0
FEATURE_KEYS = [
    *STRIPPED_KEYS,
    "joint_position",
    "joint_velocity",
    "gripper_position",
    "actions",
    "success",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
]
DATA_COLUMNS = [
    "joint_position",
    "joint_velocity",
    "gripper_position",
    "actions",
    "success",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
]
V30_INFO_KEYS = {
    "codebase_version",
    "fps",
    "features",
    "total_episodes",
    "total_frames",
    "total_tasks",
    "chunks_size",
    "data_files_size_in_mb",
    "video_files_size_in_mb",
    "data_path",
    "video_path",
    "robot_type",
    "splits",
}


def image(episode: int, tick: int, camera: int) -> np.ndarray:
    """A solid-colour RGB frame: easy to compare after lossy H.264."""
    red = (30 + episode * 40 + tick * 10) % 256
    green = 100 if camera == 0 else 50
    blue = 20 if camera == 0 else 180
    return np.full((H, W, 3), (red, green, blue), dtype=np.uint8)


def make_frame(episode: int, tick: int, *, warnings: tuple[str, ...] = ()) -> EpisodeFrame:
    """One deterministic fake tick for ``episode``, with the station's prefixed keys."""
    base = float(episode) + tick * 0.1
    observation = {
        "joint_position": np.full(7, base, dtype=np.float32),
        "joint_velocity": np.full(7, 0.5 + tick, dtype=np.float32),
        "gripper_position": np.array([0.25 + 0.1 * episode], dtype=np.float32),
        "joint_target": np.full(7, base + 0.2, dtype=np.float32),
    }
    images = {CAMERA_KEYS[0]: image(episode, tick, 0), CAMERA_KEYS[1]: image(episode, tick, 1)}
    action = (np.arange(8, dtype=np.float32) + 1) * (tick + 1) / 10
    return EpisodeFrame(
        observation=observation,
        action=action,
        images=images,
        tick=episode * 100 + tick,
        t_capture_ns=1_000_000 + tick * 66_666_667,
        t_apply_ns=1_000_000 + tick * 66_666_667 + 5_000_000,
        action_mode="joint_velocity",
        raw_action=tuple(float(value) for value in np.arange(8)),
        warnings=warnings,
    )


def open_writer(root: Path, fmt: str, *, name: str = "demo", **overrides: Any) -> DatasetWriter:
    """``open_dataset`` with the fake camera/provenance defaults, overridable per test."""
    options: dict[str, Any] = {
        "fps": FPS,
        "camera_keys": CAMERA_KEYS,
        "camera_shapes": CAMERA_SHAPES,
        "provenance": PROVENANCE,
    }
    options.update(overrides)
    return open_dataset(root, name, fmt, **options)


def record_episode(
    writer: DatasetWriter,
    *,
    task: str,
    frames: int,
    success: bool,
    warnings: tuple[str, ...] = (),
) -> int:
    """Begin, add ``frames`` deterministic ticks and finish; returns the episode index."""
    index = writer.begin_episode(task)
    for tick in range(frames):
        frame_warnings = warnings if tick == 0 else ()
        writer.add_frame(make_frame(index, tick, warnings=frame_warnings))
    result = writer.finish_episode(success)
    assert result.episode_index == index
    assert result.frames == frames
    return index


def snapshot(directory: Path) -> dict[str, str]:
    """Relative path -> sha256 of every file, to prove discarded episodes wrote nothing."""
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def read_json(path: Path) -> Any:
    """Parse a JSON file from a dataset directory."""
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Parse a JSON-lines file from a dataset directory."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_video(path: Path) -> tuple[list[np.ndarray], list[float], dict[str, Any]]:
    """Decode an MP4 with PyAV: RGB frames, their timestamps and the stream facts."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        facts = {
            "codec": stream.codec_context.name,
            "pix_fmt": stream.codec_context.pix_fmt,
            "width": stream.codec_context.width,
            "height": stream.codec_context.height,
            "fps": float(stream.average_rate),
        }
        decoded = list(container.decode(video=0))
    frames = [frame.to_ndarray(format="rgb24") for frame in decoded]
    return frames, [float(frame.time) for frame in decoded], facts
