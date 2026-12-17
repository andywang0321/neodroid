"""Pure operator logic for ``examples/teleop.py``: mapping, gripper latch, keys, pacer."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from threepio import CARTESIAN_VELOCITY_MODE, RecordingError, ThreepioError

ACTION_MODE = CARTESIAN_VELOCITY_MODE
DEFAULT_FORMAT = "v3.0"
AXIS_NAMES = ("x", "y", "z", "rx", "ry", "rz")
STATE_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw")
SPEC_CHECK_TICKS = 15


@dataclass(frozen=True)
class Options:
    """The command-line settings (the cadence is read from the station)."""

    host: str = "10.42.0.1"
    port: int = 9090
    rate: float = 15.0
    dataset: str | None = None
    task: str | None = None
    format: str = DEFAULT_FORMAT
    device: str | None = None
    device_index: int | None = None
    deadband: float = 0.05
    invert: frozenset[str] = frozenset()
    gripper_toggle: bool = True
    axis_convention: str = "ros"
    tune_port: int = 0
    tuning: str | None = None


@dataclass(frozen=True)
class DeviceState:
    """One SpaceMouse sample in the device's own axes (each in [-1, 1])."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    buttons: tuple[int, ...] = ()


@dataclass
class GripperToggle:
    """Gripper state (0.0 open / 1.0 closed) toggled on any button press edge."""

    enabled: bool = True
    closed: bool = False
    previous: tuple[int, ...] = ()

    def update(self, buttons: Sequence[int]) -> bool:
        """Advance to ``buttons``; return True when the gripper toggled."""
        current = tuple(1 if button else 0 for button in buttons)
        toggled = self.enabled and button_edge(self.previous, current)
        self.previous = current
        if toggled:
            self.closed = not self.closed
        return toggled

    def value(self) -> float:
        """The gripper component of the action: 0.0 open, 1.0 closed."""
        return 1.0 if self.closed else 0.0


def parse_invert(text: str) -> frozenset[str]:
    """Parse ``--invert`` (a comma list of x,y,z,rx,ry,rz) into axis names."""
    names = frozenset(part.strip().lower() for part in text.split(",") if part.strip())
    unknown = sorted(names - set(AXIS_NAMES))
    if unknown:
        raise ValueError(f"unknown --invert axes {unknown}; choose from {', '.join(AXIS_NAMES)}")
    return names


def snapshot(state: Any) -> DeviceState:
    """Freeze a pyspacemouse state (or a test double) as a ``DeviceState``."""
    axes = [float(getattr(state, name, 0.0) or 0.0) for name in STATE_FIELDS]
    buttons = tuple(1 if button else 0 for button in (getattr(state, "buttons", ()) or ()))
    return DeviceState(axes[0], axes[1], axes[2], axes[3], axes[4], axes[5], buttons)


def map_axes(state: DeviceState, deadband: float, invert: frozenset[str] = frozenset()) -> list[float]:
    """Map the six device axes to the linear and angular triples of the action.

    Order: x/y/z -> linear x/y/z, roll/pitch/yaw -> angular x/y/z (rx/ry/rz).
    Values inside ``deadband`` become zero, each is clamped to [-1, 1], and
    axes named in ``invert`` change sign.
    """
    raw = (state.x, state.y, state.z, state.roll, state.pitch, state.yaw)
    axes: list[float] = []
    for name, value in zip(AXIS_NAMES, raw):
        number = float(value) if math.isfinite(float(value)) else 0.0
        number = max(-1.0, min(1.0, number))
        if abs(number) <= deadband:
            number = 0.0
        axes.append(-number if name in invert else number)
    return axes


def button_edge(previous: Sequence[int], current: Sequence[int]) -> bool:
    """True when any button goes from up (0) to down (1) between the states."""
    width = max(len(previous), len(current))
    before = list(previous) + [0] * (width - len(previous))
    after = list(current) + [0] * (width - len(current))
    return any(now and not was for was, now in zip(before, after))


class Operator:
    """The operator state machine: keys, gripper, warnings and episode handles."""

    def __init__(
        self,
        robot: Any,
        options: Options,
        say: Callable[[str], None] = print,
        spec_every_ticks: int = SPEC_CHECK_TICKS,
        tuning: Callable[[], Any] | None = None,
    ) -> None:
        self.robot = robot
        self.options = options
        self.handle: Any = None
        self._say = say
        self._gripper = GripperToggle(enabled=options.gripper_toggle)
        self._warned: set[str] = set()
        self._spec_every = spec_every_ticks
        self._ticks = 0
        self.started = False
        self._tuning = tuning

    def on_key(self, key: str) -> bool:
        """Apply one key press; return True when the operator asked to quit."""
        if key in (" ", "\n", "\r"):
            self.start_episode()
        elif key in ("s", "S"):
            self.stop_episode(True)
        elif key in ("f", "F"):
            self.stop_episode(False)
        elif key in ("r", "R"):
            self.redo()
        elif key in ("q", "Q"):
            self.quit()
            return True
        return False

    def action_for(self, state: DeviceState) -> list[float]:
        """Build the 7-vector action for one sample: 6 axes then the gripper."""
        if self._gripper.update(state.buttons):
            self._say(f"[gripper] {'closed' if self._gripper.closed else 'open'}")
        values = (
            self._tuning().apply(state)
            if self._tuning is not None
            else map_axes(state, self.options.deadband, self.options.invert)
        )
        return [*values, self._gripper.value()]

    def step_once(self, state: DeviceState) -> None:
        """Send one Cartesian action from the latest sample and report warnings."""
        if not self.started:
            return  # the station rejects a step before its first reset
        self.robot.step(self.action_for(state), action_mode=ACTION_MODE)
        self._ticks += 1
        self.report_warnings()
        if self.handle is not None and self._ticks % self._spec_every == 0:
            self.check_recording()

    def start_episode(self) -> None:
        """Reset the station and, with ``--dataset``, start a new episode."""
        if self.handle is not None:
            self._say("[note] an episode is already in progress; press s, f or r")
            return
        try:
            self.robot.reset()
        except ThreepioError as exc:
            self._say(f"[error] reset failed: {exc}")
            return
        self.started = True
        dataset, task = self.options.dataset, self.options.task
        if dataset is None:
            self._say("[teleop] reset; no dataset given, nothing is recorded")
            return
        if task is None:
            self._say("[error] --task is required with --dataset")
            return
        try:
            handle = self.robot.start_recording(dataset, task, self.options.format)
        except RecordingError as exc:
            self._say(f"[error] could not start recording: {exc}")
            return
        self.handle = handle
        self._say(f"[episode {handle.episode_index}] started (dataset {handle.dataset}, {handle.format})")

    def stop_episode(self, success: bool) -> None:
        """Commit the in-progress episode as success or failure."""
        if not self._records():
            return
        handle = self.handle
        if handle is None:
            self._say("[note] no episode is being recorded; press space to start one")
            return
        try:
            data = handle.stop(success)
        except RecordingError as exc:
            self._say(f"[error] stop failed: {exc}")
            self._forget_if_inactive()
            return
        self.handle = None
        self._say(f"[episode {data['episode_index']}] stopped {data['outcome']}, {data['frames']} frames")

    def redo(self) -> None:
        """Discard the in-progress episode, reset, and start a fresh one."""
        if not self._records():
            return
        if self.handle is None:
            self._say("[note] no episode is being recorded; press space to start one")
            return
        self._discard("redo")
        self.start_episode()

    def quit(self) -> None:
        """Discard any in-progress episode; quitting never commits an episode."""
        if self.handle is not None:
            self._discard("quit")

    def close(self) -> None:
        """Discard any in-progress episode and close the robot session."""
        self.quit()
        self.robot.close()

    def report_warnings(self) -> None:
        """Print warnings new to this tick once; ``recording_aborted`` checks the spec."""
        codes = list(self.robot.last_warnings)
        new = sorted({code for code in codes if code not in self._warned})
        self._warned = set(codes)
        for code in new:
            self._say(f"[warning] {code}")
        if "recording_aborted" in new:
            self.check_recording()

    def check_recording(self) -> None:
        """Forget the handle when the station's spec reports the recording inactive."""
        handle = self.handle
        if handle is None:
            return
        recording = self.robot.spec().get("recording")
        if not isinstance(recording, Mapping) or recording.get("active") is True:
            return
        self.handle = None
        self._say(f"[episode {handle.episode_index}] recording is no longer active on the station")

    def _records(self) -> bool:
        if self.options.dataset is None:
            self._say("[note] no --dataset given: teleop only, nothing is recorded")
            return False
        return True

    def _discard(self, reason: str) -> None:
        handle = self.handle
        if handle is None:
            return
        try:
            handle.discard()
        except ThreepioError as exc:
            self._say(f"[error] discard failed: {exc}")
        self.handle = None
        self._say(f"[episode {handle.episode_index}] discarded ({reason})")

    def _forget_if_inactive(self) -> None:
        if self.handle is not None and not self.handle.active:
            self.handle = None


class Pacer:
    """Fixed-period sleeps for a client-paced loop; server-paced never sleeps."""

    def __init__(
        self,
        rate_hz: float,
        client_paced: bool,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if not math.isfinite(rate_hz) or rate_hz <= 0.0:
            raise ValueError("rate_hz must be a positive finite number")
        self._period_s = 1.0 / rate_hz
        self._client_paced = client_paced
        self._clock = clock or time.monotonic
        self._sleep = sleep or time.sleep
        self._deadline = self._clock()

    def wait(self) -> float:
        """Sleep to the next 1/rate deadline; return the seconds slept (0.0 if none)."""
        if not self._client_paced:
            return 0.0
        self._deadline += self._period_s
        now = self._clock()
        delay = self._deadline - now
        if delay <= 0.0:
            self._deadline = now  # a missed deadline is skipped, never caught up in a burst
            return 0.0
        self._sleep(delay)
        return delay
