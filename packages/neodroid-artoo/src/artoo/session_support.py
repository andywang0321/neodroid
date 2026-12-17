"""Session value types and wire-error helpers shared by the server modules."""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from neodroid_protocol import ErrorCode, dumps
from websockets.exceptions import ConnectionClosed

from .cadence import CADENCE_CLIENT, CADENCE_CLOCK
from .hardware.contract import HardwareFault


class SessionEnd(Exception):
    """An expected failure: send ``error`` with ``code`` and close the session."""

    def __init__(self, code: ErrorCode, message: str, recoverable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.recoverable = recoverable


@dataclass(frozen=True)
class SessionTiming:
    """The cadence knobs a session needs, from either station kind's config."""

    rate_hz: float
    action_timeout_s: float
    cadence: str = CADENCE_CLOCK

    @property
    def client_paced(self) -> bool:
        """True when the client owns the period: no grid sleep and no late ticks."""
        return self.cadence == CADENCE_CLIENT


class StationPort(Protocol):
    """What one session needs from the station: failures are values, success is ``None``."""

    def reset(self) -> HardwareFault | None: ...

    def apply(self, action: object, mode: str = "joint_velocity") -> HardwareFault | str | None: ...

    def observe(self) -> Mapping[str, Sequence[float]] | HardwareFault: ...

    def images(self) -> Mapping[str, np.ndarray] | HardwareFault: ...

    def spec(self) -> Mapping[str, Any]: ...


class SessionGate(Protocol):
    """The lifecycle boundary: acquire the station, release it, report state."""

    async def acquire(self) -> Any | HardwareFault: ...

    async def release(self, faulted: bool) -> None: ...

    def info(self) -> Mapping[str, Any]: ...

    def station_spec(self) -> Mapping[str, Any]: ...


@dataclass
class SessionStats:
    t0: float | None = None
    tick: int = 0
    late_actions: int = 0
    last_capture_ns: int | None = None
    captures: list[float] = field(default_factory=list)


async def send_error(
    websocket: Any,
    code: ErrorCode,
    message: str,
    recoverable: bool = False,
) -> None:
    body = {"type": "error", "code": code.value, "message": message, "recoverable": recoverable}
    try:
        await websocket.send(dumps(body))
    except ConnectionClosed:
        return


def action_mode_from(raw: object, is_hold: bool) -> str:
    """Read a per-step action mode; ``joint_velocity`` is the default."""
    if raw is None:
        return "joint_velocity"
    if not isinstance(raw, str) or not raw:
        if is_hold:
            return "joint_velocity"
        raise SessionEnd(ErrorCode.PROTOCOL, "action_mode must be a non-empty string")
    return raw


def request_seq_from(message: Mapping[str, Any]) -> int:
    """Read the request sequence number; ``0`` is allowed."""
    seq = message.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or not 0 <= seq <= 2**64 - 1:
        raise SessionEnd(ErrorCode.PROTOCOL, "request is missing an integer 'seq' in 0..2**64-1")
    return seq


def achieved_rate_hz(t0: float | None, tick: int, now: float) -> float:
    """Ticks per wall second since the reset observation; zero until the first tick."""
    if t0 is None or tick == 0:
        return 0.0
    wall_s = now - t0
    return tick / wall_s if wall_s > 0 else 0.0


def tick_jitter_ms(captures: Sequence[float]) -> float:
    """The standard deviation of the observation capture periods, in milliseconds."""
    periods = [later - earlier for earlier, later in zip(captures, captures[1:])]
    return statistics.pstdev(periods) * 1000.0 if periods else 0.0


def station_warnings(station: object) -> list[str]:
    """Non-terminal warnings from the station's most recent apply, when it reports them."""
    getter = getattr(station, "last_warnings", None)
    if not callable(getter):
        return []
    value = getter()
    return [str(item) for item in value] if value else []
