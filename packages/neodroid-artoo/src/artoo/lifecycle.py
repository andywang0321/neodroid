"""The always-on station lifecycle: warm, idle, park, recover, and shut down.

The manager is an explicit state machine over a narrow :class:`LifecycleBackend`.
It never raises for an expected hardware failure: a failed connect becomes
``FAULT`` and a value, and the next client retries. All hardware calls happen in
worker threads so the WebSocket event loop keeps serving while the arm or the
camera SDK is opening or closing.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from .config import LifecycleConfig
from .hardware.contract import HardwareFault

Clock = Callable[[], float]
Sleep = Callable[[float], Awaitable[None]]
_LOG = logging.getLogger(__name__)


class LifecycleState(str, Enum):
    """The station lifecycle states shown in ``docs/lifecycle.md``."""

    BOOT = "boot"
    WARMING = "warming"
    READY = "ready"
    ACTIVE = "active"
    IDLE = "idle"
    FAULT = "fault"
    CLOSING = "closing"


class LifecycleBackend(Protocol):
    """The hardware operations the manager needs; each call is blocking."""

    def connect(self) -> Sequence[str]: ...

    def close(self) -> None: ...

    def station(self) -> Any: ...

    def park(self) -> Sequence[str]: ...

    def pause_cameras(self) -> None: ...

    def resume_cameras(self) -> None: ...

    def spec(self) -> Mapping[str, Any]: ...


@dataclass
class LifecycleStats:
    """Counters and timings exposed through ``spec`` and the tests."""

    warm_count: int = 0
    close_count: int = 0
    park_count: int = 0
    last_warm_s: float | None = None
    last_park_s: float | None = None
    last_error: str | None = None

    def as_dict(self, state: LifecycleState) -> dict[str, Any]:
        return {
            "state": state.value,
            "warm_count": self.warm_count,
            "close_count": self.close_count,
            "park_count": self.park_count,
            "last_warm_s": self.last_warm_s,
            "last_park_s": self.last_park_s,
            "last_error": self.last_error,
        }


class LifecycleManager:
    """Own the station hardware across client sessions, never exiting on failure."""

    def __init__(
        self,
        backend: LifecycleBackend,
        config: LifecycleConfig,
        now: Clock,
        sleep: Sleep,
    ) -> None:
        self._backend = backend
        self._config = config
        self._now = now
        self._sleep = sleep
        self._state = LifecycleState.BOOT
        self._station: Any | None = None
        self._may_have_hardware = False
        self._reserved = False
        self._active = False
        self._op_lock = asyncio.Lock()
        self._warm_task: asyncio.Task[None] | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._stats = LifecycleStats()
        self._stopping = False
        self._generation = 0

    @property
    def state(self) -> LifecycleState:
        return self._state

    @property
    def station(self) -> Any | None:
        return self._station

    def info(self) -> dict[str, Any]:
        """The lifecycle state plus counters, merged into the session ``spec``."""
        return self._stats.as_dict(self._state)

    def station_spec(self) -> Mapping[str, Any]:
        """Station-owned counters; empty while no hardware is connected."""
        return self._backend.spec() if self._station is not None else {}

    async def start(self) -> None:
        """Begin listening for a client, optionally warming the hardware in the background."""
        self._stopping = False
        if self._config.warm_on_boot:
            self._start_warm_task()

    def try_reserve(self) -> bool:
        """Reserve the single client slot; a second client is refused."""
        if self._reserved or self._active or self._state is LifecycleState.CLOSING:
            return False
        self._reserved = True
        self._cancel_idle()
        if self._state is LifecycleState.BOOT:
            self._start_warm_task()
        return True

    def cancel_reservation(self) -> None:
        """Release a client slot that never acquired the station."""
        if self._active:
            return
        self._reserved = False
        if self._station is not None:
            self._start_idle_task()

    async def acquire(self) -> Any | HardwareFault:
        """Wait for the hardware and return the station, or a retryable fault."""
        station = await self._ensure_ready()
        if isinstance(station, HardwareFault):
            return station
        await asyncio.to_thread(self._backend.resume_cameras)
        async with self._op_lock:
            self._active = True
            self._reserved = True
            self._state = LifecycleState.ACTIVE
        return self._station

    async def release(self, faulted: bool) -> None:
        """End the client session: park and idle, or close and fault."""
        self._reserved = False
        if not self._active:
            self.cancel_reservation()
            return
        self._active = False
        if faulted:
            await self._fail("session hardware fault")
            return
        started = self._now()
        problems = list(await asyncio.to_thread(self._backend.park))
        await asyncio.to_thread(self._backend.pause_cameras)
        self._stats.park_count += 1
        self._stats.last_park_s = self._now() - started
        if problems:
            await self._fail("; ".join(problems))
            return
        async with self._op_lock:
            self._state = LifecycleState.IDLE
        self._start_idle_task()

    async def shutdown(self) -> None:
        """Stop the idle timer and release the hardware, whatever state it is in."""
        self._stopping = True
        self._cancel_idle()
        self._cancel_warm()
        await self._close_backend()
        async with self._op_lock:
            self._state = LifecycleState.BOOT

    async def _ensure_ready(self) -> Any | HardwareFault:
        if self._station is not None and self._state in (LifecycleState.READY, LifecycleState.IDLE):
            return self._station
        if self._state is LifecycleState.FAULT:
            self._start_warm_task()
        task = self._warm_task or self._start_warm_task()
        try:
            await asyncio.wait_for(asyncio.shield(task), self._config.connect_timeout_s)
        except asyncio.TimeoutError:
            return HardwareFault(kind="timeout", message="hardware did not become ready in time")
        if self._station is not None and self._state is not LifecycleState.FAULT:
            return self._station
        return HardwareFault(kind="connection", message=self._stats.last_error or "hardware unavailable")

    def _start_warm_task(self) -> asyncio.Task[None]:
        if self._warm_task is not None and not self._warm_task.done():
            return self._warm_task
        self._warm_task = asyncio.create_task(self._warm())
        return self._warm_task

    async def _warm(self) -> None:
        async with self._op_lock:
            if self._state in (LifecycleState.READY, LifecycleState.ACTIVE, LifecycleState.IDLE):
                return
            self._state = LifecycleState.WARMING
            started = self._now()
            self._may_have_hardware = True
            generation = self._generation
            problems = list(await asyncio.to_thread(self._backend.connect))
            if generation != self._generation or self._stopping:
                await asyncio.to_thread(self._backend.close)
                self._may_have_hardware = False
                return
            if not problems:
                try:
                    self._station = self._backend.station()
                except (AttributeError, RuntimeError) as exc:
                    problems = [str(exc)]
            if problems:
                _LOG.warning("hardware warm-up failed: %s", "; ".join(problems))
                await asyncio.to_thread(self._backend.close)
                self._may_have_hardware = False
                self._stats.last_error = "; ".join(problems)
                self._state = LifecycleState.FAULT
                return
            self._stats.warm_count += 1
            self._stats.last_warm_s = self._now() - started
            self._state = LifecycleState.READY
        if not self._reserved:
            self._start_idle_task()

    async def _fail(self, reason: str) -> None:
        _LOG.warning("station fault: %s", reason)
        self._stats.last_error = reason
        await self._close_backend()
        async with self._op_lock:
            self._state = LifecycleState.FAULT

    async def _close_backend(self) -> None:
        self._generation += 1
        if not self._may_have_hardware:
            return
        station, self._station = self._station, None
        self._may_have_hardware = False
        await asyncio.to_thread(self._backend.close)
        if station is not None:
            self._stats.close_count += 1

    def _start_idle_task(self) -> None:
        self._cancel_idle()
        if self._stopping:
            return
        self._idle_task = asyncio.create_task(self._idle_close())

    def _cancel_idle(self) -> None:
        if self._idle_task is not None:
            self._idle_task.cancel()
            self._idle_task = None

    def _cancel_warm(self) -> None:
        if self._warm_task is not None:
            self._warm_task.cancel()
            self._warm_task = None

    async def _idle_close(self) -> None:
        await self._sleep(self._config.idle_grace_s)
        async with self._op_lock:
            if self._reserved or self._active or self._state not in (LifecycleState.READY, LifecycleState.IDLE):
                return
            self._state = LifecycleState.CLOSING
        await self._close_backend()
        async with self._op_lock:
            self._state = LifecycleState.BOOT


def loop_clock() -> Clock:
    """A monotonic clock for production; tests inject their own."""
    import time

    return time.monotonic


def loop_sleep(seconds: float) -> Awaitable[None]:
    """An asyncio sleep for production; tests inject their own."""
    return asyncio.sleep(seconds)
