"""Test doubles and the file loader for the SpaceMouse teleop helper (examples/)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from threepio import RecordingError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def load_teleop() -> Any:
    """Load ``examples/teleop.py`` (and the sibling core it imports) by file path."""
    core = _load_module("teleop_core", EXAMPLES / "teleop_core.py")
    sys.modules["teleop_core"] = core
    _load_module("teleop_tuning", EXAMPLES / "teleop_tuning.py")
    return _load_module("teleop_helper", EXAMPLES / "teleop.py")


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FakeHandle:
    """A ``RecordingHandle``-like object: stop commits, discard drops, active tracks ownership."""

    def __init__(self, robot: FakeRobot, episode_index: int, dataset: str, task: str, fmt: str, frames: int) -> None:
        self._robot = robot
        self.episode_index = episode_index
        self.dataset = dataset
        self.task = task
        self.format = fmt
        self.frames = frames
        self.outcomes: list[bool] = []

    @property
    def active(self) -> bool:
        return self._robot._recording is self

    def stop(self, success: bool = True) -> dict[str, Any]:
        if not self.active:
            raise RecordingError("not_recording", "this recording handle is no longer active")
        self.outcomes.append(success)
        self._robot._recording = None
        return {
            "dataset": self.dataset,
            "format": self.format,
            "episode_index": self.episode_index,
            "outcome": "success" if success else "failure",
            "success": 1.0 if success else 0.0,
            "frames": self.frames,
        }

    def discard(self) -> dict[str, Any]:
        if not self.active:
            raise RecordingError("not_recording", "this recording handle is no longer active")
        self._robot._recording = None
        return {"dataset": self.dataset, "format": self.format, "episode_index": self.episode_index}


class FakeRobot:
    """A duck-typed ``Robot``: records calls, answers spec, hands out ``FakeHandle``s."""

    def __init__(
        self,
        formats: tuple[str, ...] = ("v3.0",),
        modes: tuple[str, ...] = ("joint_velocity", "cartesian_velocity"),
        cadence: str = "client",
    ) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.steps: list[tuple[list[float], str]] = []
        self.handles: list[FakeHandle] = []
        self.formats = formats
        self.modes = modes
        self.cadence = cadence
        self.frames = 3
        self.fail_start: str | None = None
        self.force_inactive = False
        self.step_error: BaseException | None = None
        self.closed = False
        self._recording: FakeHandle | None = None
        self._warnings: list[str] = []

    @property
    def manifest(self) -> Any:
        return SimpleNamespace(
            action_modes={mode: object() for mode in self.modes},
            recording=SimpleNamespace(formats=self.formats),
        )

    @property
    def last_warnings(self) -> list[str]:
        warnings, self._warnings = self._warnings, []
        return warnings

    def push_warning(self, code: str) -> None:
        self._warnings.append(code)

    def reset(self) -> dict[str, Any]:
        self.calls.append(("reset",))
        self._recording = None
        return {"neodroid/tick": 0}

    def start_recording(self, dataset: str, task: str, format: str = "v3.0") -> FakeHandle:
        self.calls.append(("start_recording", dataset, task, format))
        if self._recording is not None:
            raise RecordingError("already_recording", "a recording is already in progress")
        if self.fail_start is not None:
            raise RecordingError(self.fail_start, "refused")
        handle = FakeHandle(self, len(self.handles), dataset, task, format, self.frames)
        self.handles.append(handle)
        self._recording = handle
        return handle

    def step(self, action: Any, action_mode: str = "joint_velocity") -> dict[str, Any]:
        if self.step_error is not None:
            raise self.step_error
        self.steps.append((list(action), action_mode))
        return {"neodroid/tick": len(self.steps)}

    def spec(self) -> dict[str, Any]:
        self.calls.append(("spec",))
        active = self._recording is not None and not self.force_inactive
        return {"cadence": self.cadence, "recording": {"active": active, "dataset": None, "format": None}}

    def close(self) -> None:
        self.closed = True
        self._recording = None


class ScriptedDevice:
    """A fake SpaceMouse source: returns the scripted snapshots in order, then the last."""

    def __init__(self, states: list[Any]) -> None:
        if not states:
            raise ValueError("at least one state is required")
        self._states = list(states)
        self._reads = 0
        self.error: BaseException | None = None

    def latest(self) -> Any:
        state = self._states[min(self._reads, len(self._states) - 1)]
        self._reads += 1
        return state


class ScriptedKeys:
    """A fake terminal: ``read()`` returns the next scripted key chunk, then ``''``."""

    def __init__(self, presses: list[str]) -> None:
        self._presses = list(presses)

    def read(self) -> str:
        return self._presses.pop(0) if self._presses else ""


class FakeClock:
    """A manual clock: ``sleep`` advances it and records the slept seconds."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeMouseDevice:
    """A minimal pyspacemouse-like device: ``read()`` returns one fixed state or raises."""

    def __init__(self, state: Any | None = None, error: BaseException | None = None) -> None:
        self.state = (
            state
            if state is not None
            else SimpleNamespace(x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0, buttons=())
        )
        self.error = error
        self.closed = False
        self.reads = 0

    def read(self) -> Any:
        self.reads += 1
        if self.error is not None:
            raise self.error
        return self.state

    def close(self) -> None:
        self.closed = True
