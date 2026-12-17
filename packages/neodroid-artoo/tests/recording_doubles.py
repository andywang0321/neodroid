"""In-memory doubles for the recording tests: a fake writer, frames and a station.

The fake writer implements the ``DatasetWriter`` interface from design 04 and
the fake frame has the same fields as ``artoo.recording.frames.EpisodeFrame``.
The real writer modules are owned by the parallel writers branch; these doubles
keep the recorder and session tests independent of them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from artoo.datasets_config import DatasetsConfig
from artoo.hardware.contract import HardwareFault
from artoo.recording.settings import RecorderConfig
from artoo.recording.values import PendingObservation

CAMERA_KEYS = ("observation/wrist_image_left", "observation/exterior_image_1_left")
STREAM_SHAPE = (18, 32, 3)
RECORD_SHAPE = (72, 128, 3)
JOINT_ACTION = [0.5, 0.0, -0.25, 0.0, 0.0, 0.0, 0.0, 0.4]
CARTESIAN_ACTION = [0.5, -0.25, 0.0, 0.0, 0.0, 0.0, 0.6]


def recorder_config(root: Path, **dataset_overrides: Any) -> RecorderConfig:
    """A :class:`RecorderConfig` whose space thresholds are tiny, for a temp root."""
    datasets = {
        "root": str(root),
        "port": 0,
        "min_free_gb": 0.0001,
        "abort_free_gb": 0.00005,
    }
    datasets.update(dataset_overrides)
    return RecorderConfig(
        datasets=DatasetsConfig(**datasets),
        fps=100.0,
        camera_keys=CAMERA_KEYS,
        camera_shapes={key: RECORD_SHAPE[:2] for key in CAMERA_KEYS},
        provenance={"station": "test"},
    )


def disk_usage_gb(gigabytes: float) -> SimpleNamespace:
    """A ``shutil.disk_usage`` result with ``gigabytes`` GiB free."""
    total = int(1000 * 1024**3)
    return SimpleNamespace(total=total, used=total - int(gigabytes * 1024**3), free=int(gigabytes * 1024**3))


@dataclass(frozen=True)
class FakeFrame:
    """Same fields as ``artoo.recording.frames.EpisodeFrame``."""

    observation: Mapping[str, np.ndarray]
    action: np.ndarray
    images: Mapping[str, np.ndarray]
    tick: int
    t_capture_ns: int
    t_apply_ns: int
    action_mode: str
    raw_action: tuple[float, ...]
    warnings: tuple[str, ...] = ()


def fake_frame(**fields: Any) -> FakeFrame:
    """The ``frame_factory`` injected into :class:`artoo.recording.recorder.Recorder`."""
    return FakeFrame(**fields)


@dataclass
class FakeEpisode:
    index: int
    task: str
    frames: list[FakeFrame]
    success: bool | None = None


@dataclass(frozen=True)
class FakeEpisodeResult:
    episode_index: int
    frames: int
    success: float
    total_episodes: int
    total_frames: int


class FakeWriter:
    """A ``DatasetWriter`` double: episodes commit on finish, vanish on discard."""

    def __init__(self, name: str = "demo", fmt: str = "v3.0") -> None:
        self.name = name
        self.format = fmt
        self.episodes: list[FakeEpisode] = []
        self.discarded: list[int] = []
        self.closed = False
        self.begin_error: Exception | None = None
        self.add_error: Exception | None = None
        self.finish_error: Exception | None = None
        self.discard_error: Exception | None = None
        self.close_error: Exception | None = None
        self._next_index = 0
        self._active: FakeEpisode | None = None

    @property
    def active_task(self) -> str | None:
        return self._active.task if self._active is not None else None

    def begin_episode(self, task: str) -> int:
        if self.begin_error is not None:
            raise self.begin_error
        self._active = FakeEpisode(index=self._next_index, task=task, frames=[])
        return self._next_index

    def add_frame(self, frame: FakeFrame) -> None:
        if self.add_error is not None:
            raise self.add_error
        if self._active is None:
            raise RuntimeError("add_frame without begin_episode")
        self._active.frames.append(frame)

    def finish_episode(self, success: bool) -> FakeEpisodeResult:
        if self.finish_error is not None:
            raise self.finish_error
        if self._active is None:
            raise RuntimeError("finish_episode without begin_episode")
        episode = self._active
        episode.success = bool(success)
        self.episodes.append(episode)
        self._active = None
        self._next_index += 1
        total_frames = sum(len(item.frames) for item in self.episodes)
        return FakeEpisodeResult(
            episode_index=episode.index,
            frames=len(episode.frames),
            success=1.0 if success else 0.0,
            total_episodes=len(self.episodes),
            total_frames=total_frames,
        )

    def discard_episode(self) -> None:
        if self.discard_error is not None:
            raise self.discard_error
        if self._active is not None:
            self.discarded.append(self._active.index)
            self._active = None

    def close(self) -> None:
        if self.close_error is not None:
            raise self.close_error
        self.closed = True


class FakeWriters:
    """An ``open_dataset`` double: records the factory call and hands out fake writers."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.writers: list[FakeWriter] = []
        self.fail_with: Exception | None = None

    def __call__(
        self,
        root: Path,
        name: str,
        fmt: str,
        *,
        fps: float,
        camera_keys: Sequence[str],
        camera_shapes: Mapping[str, tuple[int, int]],
        provenance: Mapping[str, Any],
    ) -> FakeWriter:
        self.calls.append(
            {
                "root": Path(root),
                "name": name,
                "format": fmt,
                "fps": fps,
                "camera_keys": tuple(camera_keys),
                "camera_shapes": dict(camera_shapes),
                "provenance": dict(provenance),
            }
        )
        if self.fail_with is not None:
            raise self.fail_with
        writer = FakeWriter(name, fmt)
        self.writers.append(writer)
        return writer

    @property
    def last(self) -> FakeWriter:
        return self.writers[-1]


@dataclass
class RecordingStation:
    """A ``StationPort`` double with both modes, record images and canonical actions."""

    camera_keys: tuple[str, ...] = CAMERA_KEYS
    q: list[float] = field(default_factory=lambda: [0.0] * 7)
    gripper: float = 0.25
    canonical: tuple[float, ...] | None = None
    apply_warnings: tuple[str, ...] = ()
    record_reads: int = 0
    ik_failure: bool = False
    reset_fault: HardwareFault | None = None
    apply_fault: HardwareFault | None = None
    observe_fault: HardwareFault | None = None
    record_fault: HardwareFault | None = None

    def reset(self) -> HardwareFault | None:
        if self.reset_fault is not None:
            return self.reset_fault
        self.q = [0.0] * 7
        self.gripper = 0.25
        self.canonical = None
        self.apply_warnings = ()
        return None

    def apply(self, action: object, mode: str = "joint_velocity") -> HardwareFault | str | None:
        if self.apply_fault is not None:
            return self.apply_fault
        self.apply_warnings = ()
        if action is None:
            self.canonical = None
            return None
        values = [float(value) for value in action]  # type: ignore[union-attr]
        if mode == "joint_velocity":
            self._apply_joint(values)
        elif mode == "cartesian_velocity":
            self._apply_cartesian(values)
        else:
            return f"unsupported action mode {mode!r}"
        return None

    def observe(self) -> dict[str, list[float]] | HardwareFault:
        if self.observe_fault is not None:
            return self.observe_fault
        return {
            "observation/joint_position": list(self.q),
            "observation/joint_velocity": [0.0] * 7,
            "observation/gripper_position": [self.gripper],
            "observation/joint_target": list(self.q),
        }

    def images(self) -> dict[str, np.ndarray]:
        return {key: np.full(STREAM_SHAPE, 7, dtype=np.uint8) for key in self.camera_keys}

    def record_images(self) -> dict[str, np.ndarray] | HardwareFault:
        self.record_reads += 1
        if self.record_fault is not None:
            return self.record_fault
        fill = 100 + self.record_reads % 100
        return {key: np.full(RECORD_SHAPE, fill, dtype=np.uint8) for key in self.camera_keys}

    def last_canonical_action(self) -> tuple[float, ...] | None:
        return self.canonical

    def last_warnings(self) -> tuple[str, ...]:
        return self.apply_warnings

    def spec(self) -> dict[str, int]:
        return {"action_normalizations": 0}

    def _apply_joint(self, values: list[float]) -> None:
        scale = max(max(abs(value) for value in values[:7]), 1.0)
        self.canonical = tuple(value / scale for value in values[:7]) + (min(max(values[7], 0.0), 1.0),)
        self.q = [q + 0.2 * move for q, move in zip(self.q, self.canonical[:7])]
        self.gripper = self.canonical[7]

    def _apply_cartesian(self, values: list[float]) -> None:
        gripper = min(max(values[6], 0.0), 1.0)
        if self.ik_failure:
            self.canonical = None
            self.apply_warnings = ("ik_failure",)
            return
        moves = [min(max(0.01 * value, -0.2), 0.2) for value in values[:3]] + [0.0] * 4
        self.canonical = tuple(round(move / 0.2, 6) for move in moves) + (gripper,)
        self.q = [q + move for q, move in zip(self.q, moves)]
        self.gripper = gripper


def pending_observation(tick: int = 0, gripper: float = 0.25, t_capture_ns: int = 1000) -> PendingObservation:
    """A small pending observation with plain, recognisable values and record images."""
    values = {
        "observation/joint_position": [0.1 * tick + index for index in range(7)],
        "observation/joint_velocity": [0.01 * tick] * 7,
        "observation/gripper_position": [gripper],
        "observation/joint_target": [0.1 * tick + index for index in range(7)],
    }
    images = {key: np.full(RECORD_SHAPE, 40 + tick, dtype=np.uint8) for key in CAMERA_KEYS}
    return PendingObservation(values=values, images=images, tick=tick, t_capture_ns=t_capture_ns)
