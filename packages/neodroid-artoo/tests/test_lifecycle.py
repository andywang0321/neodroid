"""Lifecycle state machine tests: fake backend, fake clock, no hardware."""

from __future__ import annotations

import asyncio
import threading
import unittest
from collections.abc import Sequence
from typing import Any

from artoo.lifecycle import LifecycleConfig, LifecycleManager, LifecycleState

CONFIG = LifecycleConfig(warm_on_boot=True, idle_grace_s=300.0, connect_timeout_s=1.0)


class FakeClock:
    """A clock whose sleeps block until the test expires them."""

    def __init__(self) -> None:
        self.time = 0.0
        self.sleeps: list[float] = []
        self._waiters: list[asyncio.Event] = []

    def now(self) -> float:
        return self.time

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        event = asyncio.Event()
        self._waiters.append(event)
        await event.wait()
        self.time += seconds

    def expire(self) -> None:
        for event in self._waiters:
            event.set()
        self._waiters.clear()


class FakeBackend:
    """A blocking fake backend that records every lifecycle call."""

    def __init__(self) -> None:
        self.connect_problems: list[Sequence[str]] = []
        self.connect_count = 0
        self.close_count = 0
        self.park_count = 0
        self.pause_count = 0
        self.resume_count = 0
        self.park_problems: Sequence[str] = ()
        self.threads: set[str] = set()
        self.gate: object | None = None
        self._station = object()

    def connect(self) -> Sequence[str]:
        self.connect_count += 1
        self.threads.add(threading.current_thread().name)
        if self.gate is not None:
            self.gate.wait(2.0)  # type: ignore[attr-defined]
        return self.connect_problems.pop(0) if self.connect_problems else []

    def close(self) -> None:
        self.close_count += 1

    def station(self) -> Any:
        return self._station

    def park(self) -> Sequence[str]:
        self.park_count += 1
        return self.park_problems

    def pause_cameras(self) -> None:
        self.pause_count += 1

    def resume_cameras(self) -> None:
        self.resume_count += 1

    def spec(self) -> dict[str, Any]:
        return {"action_normalizations": 0}


async def wait_until(predicate: Any, timeout_s: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition was not reached before the timeout")


def manager(
    backend: FakeBackend,
    clock: FakeClock,
    config: LifecycleConfig = CONFIG,
) -> LifecycleManager:
    return LifecycleManager(backend, config, clock.now, clock.sleep)


class LifecycleCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.backend = FakeBackend()
        self.clock = FakeClock()
        self.manager = manager(self.backend, self.clock)

    async def start_ready(self) -> None:
        await self.manager.start()
        await wait_until(lambda: self.manager.state is LifecycleState.READY)

    async def acquire(self) -> Any:
        self.assertTrue(self.manager.try_reserve())
        return await self.manager.acquire()


class TestWarmAndAcquire(LifecycleCase):
    async def test_warm_on_boot_connects_without_a_client(self) -> None:
        await self.start_ready()
        self.assertEqual(self.backend.connect_count, 1)
        self.assertIn("asyncio", self.backend.threads.pop())

    async def test_acquire_resumes_cameras_and_becomes_active(self) -> None:
        await self.start_ready()
        station = await self.acquire()
        self.assertIs(station, self.backend.station())
        self.assertEqual(self.manager.state, LifecycleState.ACTIVE)
        self.assertEqual(self.backend.resume_count, 1)
        self.assertEqual(self.backend.pause_count, 0)

    async def test_release_parks_pauses_and_starts_idle(self) -> None:
        await self.start_ready()
        await self.acquire()
        await self.manager.release(faulted=False)
        self.assertEqual(self.manager.state, LifecycleState.IDLE)
        self.assertEqual(self.backend.park_count, 1)
        self.assertEqual(self.backend.pause_count, 1)

    async def test_warm_reconnect_does_not_connect_again(self) -> None:
        await self.start_ready()
        await self.acquire()
        await self.manager.release(faulted=False)
        await self.acquire()
        self.assertEqual(self.backend.connect_count, 1)
        self.assertEqual(self.backend.resume_count, 2)


class TestIdle(LifecycleCase):
    async def test_idle_grace_closes_the_hardware_once(self) -> None:
        await self.start_ready()
        await self.acquire()
        await self.manager.release(faulted=False)
        await asyncio.sleep(0.01)
        self.clock.expire()
        await wait_until(lambda: self.manager.state is LifecycleState.BOOT)
        self.assertEqual(self.backend.close_count, 1)
        await self.manager.shutdown()
        self.assertEqual(self.backend.close_count, 1)

    async def test_boot_warm_also_closes_after_grace(self) -> None:
        await self.start_ready()
        self.clock.expire()
        await wait_until(lambda: self.manager.state is LifecycleState.BOOT)
        self.assertEqual(self.backend.close_count, 1)

    async def test_a_client_cancels_the_idle_timer(self) -> None:
        await self.start_ready()
        self.assertTrue(self.manager.try_reserve())
        await self.manager.acquire()
        self.clock.expire()
        await asyncio.sleep(0.01)
        self.assertEqual(self.manager.state, LifecycleState.ACTIVE)
        self.assertEqual(self.backend.close_count, 0)


class TestFaults(LifecycleCase):
    async def test_connect_failure_is_a_retryable_fault(self) -> None:
        self.backend.connect_problems = [["arm unavailable"]]
        await self.manager.start()
        await wait_until(lambda: self.manager.state is LifecycleState.FAULT)
        self.assertIn("arm unavailable", self.manager.info()["last_error"])

        station = await self.acquire()
        self.assertIs(station, self.backend.station())
        self.assertEqual(self.backend.connect_count, 2)
        self.assertEqual(self.manager.state, LifecycleState.ACTIVE)

    async def test_park_failure_closes_and_faults(self) -> None:
        self.backend.park_problems = ["park refused"]
        await self.start_ready()
        await self.acquire()
        await self.manager.release(faulted=False)
        self.assertEqual(self.manager.state, LifecycleState.FAULT)
        self.assertEqual(self.backend.close_count, 1)

    async def test_faulted_release_closes_without_parking(self) -> None:
        await self.start_ready()
        await self.acquire()
        await self.manager.release(faulted=True)
        self.assertEqual(self.manager.state, LifecycleState.FAULT)
        self.assertEqual(self.backend.park_count, 0)
        self.assertEqual(self.backend.close_count, 1)

    async def test_connect_timeout_is_a_value(self) -> None:
        self.manager = manager(
            self.backend,
            self.clock,
            LifecycleConfig(warm_on_boot=False, idle_grace_s=300.0, connect_timeout_s=0.001),
        )

        class SlowBackend(FakeBackend):
            def connect(self) -> Sequence[str]:
                super().connect()
                import time

                time.sleep(0.02)
                return []

        self.backend = SlowBackend()
        self.manager = manager(
            self.backend,
            self.clock,
            LifecycleConfig(warm_on_boot=False, idle_grace_s=300.0, connect_timeout_s=0.001),
        )
        await self.manager.start()
        self.manager.try_reserve()
        outcome = await self.manager.acquire()
        self.assertEqual(getattr(outcome, "kind", None), "timeout")


class TestReservationAndShutdown(LifecycleCase):
    async def test_second_client_is_refused(self) -> None:
        self.assertTrue(self.manager.try_reserve())
        self.assertFalse(self.manager.try_reserve())
        self.manager.cancel_reservation()
        self.assertTrue(self.manager.try_reserve())

    async def test_shutdown_in_every_state_releases_once(self) -> None:
        await self.manager.shutdown()
        self.assertEqual(self.backend.close_count, 0)
        await self.start_ready()
        await self.manager.shutdown()
        self.assertEqual(self.backend.close_count, 1)
        self.assertEqual(self.manager.state, LifecycleState.BOOT)

    async def test_shutdown_while_active_closes_without_parking(self) -> None:
        await self.start_ready()
        await self.acquire()
        await self.manager.shutdown()
        self.assertEqual(self.backend.close_count, 1)
        self.assertEqual(self.backend.pause_count, 0)
        self.assertEqual(self.manager.state, LifecycleState.BOOT)

    async def test_shutdown_while_idle_closes_again(self) -> None:
        await self.start_ready()
        await self.acquire()
        await self.manager.release(faulted=False)
        await self.manager.shutdown()
        self.assertEqual(self.backend.close_count, 1)
        self.assertEqual(self.manager.state, LifecycleState.BOOT)

    async def test_shutdown_while_faulted_is_clean(self) -> None:
        self.backend.connect_problems = [["arm offline"]]
        await self.manager.start()
        await wait_until(lambda: self.manager.state is LifecycleState.FAULT)
        await self.manager.shutdown()
        self.assertEqual(self.manager.state, LifecycleState.BOOT)
        self.assertEqual(self.backend.close_count, 1)

    async def test_shutdown_while_warming_closes_the_partial_backend(self) -> None:
        self.backend.gate = __import__("threading").Event()
        await self.manager.start()
        await wait_until(lambda: self.manager.state is LifecycleState.WARMING)
        await self.manager.shutdown()
        self.backend.gate.set()
        self.assertEqual(self.backend.close_count, 1)
        self.assertEqual(self.manager.state, LifecycleState.BOOT)
