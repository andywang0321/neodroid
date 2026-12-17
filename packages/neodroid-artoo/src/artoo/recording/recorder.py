"""One session's recording state machine (design 04 §Recording module).

The recorder owns at most one in-progress episode. It pairs each pending
observation with the next applied action, hands the resulting frame to the
writer, and turns writer/space failures into :class:`RecordingError` values
carrying a wire code. A writer is opened per ``record_start`` and closed after
``stop``/``discard``/``abort``; ``abort`` finalises a partial episode with
``success=0`` and never raises out of session cleanup.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .settings import RecorderConfig
from .store import dataset_format
from .values import PendingObservation, RecordingError, free_gb, plain_key, start_problem, step_action

if TYPE_CHECKING:
    from .frames import EpisodeFrame
    from .writers import DatasetWriter

WriterFactory = Callable[..., "DatasetWriter"]
FrameFactory = Callable[..., "EpisodeFrame"]


class Recorder:
    """The recording state machine for one session."""

    def __init__(
        self,
        config: RecorderConfig,
        writer_factory: WriterFactory | None = None,
        frame_factory: FrameFactory | None = None,
    ) -> None:
        self._config = config
        self._writer_factory = writer_factory or _open_writer
        self._frame_factory = frame_factory or _episode_frame
        self._writer: DatasetWriter | None = None
        self._dataset: str | None = None
        self._format: str | None = None
        self._episode_index: int | None = None
        self._frames = 0
        self._pending: PendingObservation | None = None

    @property
    def active(self) -> bool:
        """True while an episode is open."""
        return self._writer is not None

    def spec(self) -> dict[str, Any]:
        """The ``spec_response.data.recording`` block."""
        if not self.active:
            return {"active": False, "dataset": None, "format": None}
        return {"active": True, "dataset": self._dataset, "format": self._format}

    def start(self, dataset: str, task: str, fmt: str) -> dict[str, Any]:
        """Open the dataset, begin an episode and return the ``record_started`` data."""
        if self.active:
            raise RecordingError("already_recording", f"dataset {self._dataset!r} is already recording")
        problem = start_problem(dataset, task, fmt)
        if problem is not None:
            raise problem
        self._require_space(self._config.datasets.min_free_gb)
        existing = dataset_format(self._root, dataset)
        if existing is not None and existing != fmt:
            raise RecordingError("format_mismatch", f"dataset {dataset!r} is {existing}, requested {fmt!r}")
        writer = self._open(dataset, fmt)
        try:
            episode_index = int(writer.begin_episode(task))
        except Exception as exc:
            _close_quietly(writer)
            raise RecordingError("dataset_error", f"cannot begin episode: {exc}") from exc
        self._writer = writer
        self._dataset, self._format = dataset, fmt
        self._episode_index = episode_index
        self._frames = 0
        self._pending = None
        return {"dataset": dataset, "format": fmt, "task": task, "episode_index": episode_index}

    def pending(self, observation: PendingObservation) -> None:
        """Make ``observation`` the first half of the next recorded frame."""
        if self.active:
            self._pending = observation

    def step(
        self,
        action: Sequence[float] | None,
        mode: str,
        raw_action: tuple[float, ...] | None,
        t_apply_ns: int,
        warnings: Sequence[str],
    ) -> None:
        """Pair the pending observation with the applied action and write one frame."""
        writer = self._require_active()
        pending = self._pending
        if pending is None:
            self.abort()
            raise RecordingError("not_recording", "no pending observation for this step")
        canonical, recorded_mode, raw = step_action(action, mode, raw_action, pending.values)
        self._guard_abort_space()
        frame = self._frame(pending, canonical, recorded_mode, raw, t_apply_ns, warnings)
        try:
            writer.add_frame(frame)
        except Exception as exc:
            self.abort()
            raise RecordingError("dataset_error", f"writer rejected tick {pending.tick}: {exc}") from exc
        self._frames += 1
        self._pending = None

    def stop(self, success: bool) -> dict[str, Any]:
        """Commit the episode and return the ``record_stopped`` data."""
        writer = self._require_active()
        data = self._stop_data(success)
        try:
            writer.finish_episode(bool(success))
        except Exception as exc:
            self._retire()
            raise RecordingError("dataset_error", f"cannot finish episode: {exc}") from exc
        self._retire()
        return data

    def discard(self) -> dict[str, Any]:
        """Drop the in-progress episode without changing the dataset."""
        writer = self._require_active()
        data = {"dataset": self._dataset, "format": self._format, "episode_index": self._episode_index}
        try:
            writer.discard_episode()
        except Exception as exc:
            self._retire()
            raise RecordingError("dataset_error", f"cannot discard episode: {exc}") from exc
        self._retire()
        return data

    def abort(self) -> None:
        """Finalise an in-progress episode as aborted (success=0); never raises."""
        writer = self._writer
        if writer is None:
            return
        try:
            writer.finish_episode(False)
        except Exception:
            _discard_quietly(writer)
        self._retire()

    @property
    def _root(self) -> Path:
        return Path(self._config.datasets.root).expanduser()

    def _require_active(self) -> DatasetWriter:
        if self._writer is None:
            raise RecordingError("not_recording", "no episode is being recorded")
        return self._writer

    def _require_space(self, threshold_gb: float) -> None:
        available = free_gb(self._root)
        if available < threshold_gb:
            raise RecordingError("insufficient_space", f"{available:.2f} GiB free, need {threshold_gb:g} GiB")

    def _guard_abort_space(self) -> None:
        available = free_gb(self._root)
        threshold = self._config.datasets.abort_free_gb
        if available < threshold:
            self.abort()
            raise RecordingError("insufficient_space", f"{available:.2f} GiB free is below abort_free_gb {threshold:g}")

    def _open(self, dataset: str, fmt: str) -> DatasetWriter:
        try:
            return self._writer_factory(
                self._root,
                dataset,
                fmt,
                fps=self._config.fps,
                camera_keys=self._config.camera_keys,
                camera_shapes=self._config.camera_shapes,
                provenance=self._config.provenance,
            )
        except Exception as exc:
            raise RecordingError("dataset_error", f"cannot open dataset {dataset!r}: {exc}") from exc

    def _stop_data(self, success: bool) -> dict[str, Any]:
        return {
            "dataset": self._dataset,
            "format": self._format,
            "episode_index": self._episode_index,
            "outcome": "success" if success else "failure",
            "success": 1.0 if success else 0.0,
            "frames": self._frames,
        }

    def _retire(self) -> None:
        writer, self._writer = self._writer, None
        self._dataset = self._format = self._episode_index = None
        self._frames = 0
        self._pending = None
        if writer is not None:
            _close_quietly(writer)

    def _frame(
        self,
        pending: PendingObservation,
        action: Sequence[float],
        mode: str,
        raw_action: tuple[float, ...],
        t_apply_ns: int,
        warnings: Sequence[str],
    ) -> EpisodeFrame:
        observation = {plain_key(key): np.asarray(value, dtype=np.float32) for key, value in pending.values.items()}
        images = {key: np.asarray(image) for key, image in pending.images.items()}
        return self._frame_factory(
            observation=observation,
            action=np.asarray(action, dtype=np.float32),
            images=images,
            tick=pending.tick,
            t_capture_ns=pending.t_capture_ns,
            t_apply_ns=t_apply_ns,
            action_mode=mode,
            raw_action=tuple(raw_action),
            warnings=tuple(warnings),
        )


def _open_writer(root: Path, name: str, fmt: str, **kwargs: Any) -> DatasetWriter:
    from .writers import open_dataset

    return open_dataset(root, name, fmt, **kwargs)


def _episode_frame(**fields: Any) -> EpisodeFrame:
    from .frames import EpisodeFrame

    return EpisodeFrame(**fields)


def _close_quietly(writer: DatasetWriter) -> None:
    with contextlib.suppress(Exception):
        writer.close()


def _discard_quietly(writer: DatasetWriter) -> None:
    with contextlib.suppress(Exception):
        writer.discard_episode()
