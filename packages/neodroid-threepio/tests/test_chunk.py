"""ChunkedPolicy: one action per act(), refresh at the horizon, prefetch thread."""

from __future__ import annotations

import threading
import unittest
from typing import Any

import numpy as np
import threepio
from threepio.chunk import ChunkedPolicy

HORIZON = 15


class CountingPolicy:
    """Returns a chunk whose every row equals the call number."""

    def __init__(self, length: int = HORIZON) -> None:
        self.length = length
        self.calls = 0

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return {"actions": np.full((self.length, 8), float(self.calls))}


class BlockingPolicy(CountingPolicy):
    """Blocks on the second call until the test releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        if self.calls > 1:
            self.started.set()
            self.release.wait(5.0)
        return {"actions": np.full((self.length, 8), float(self.calls))}


def acting(chunked: ChunkedPolicy, count: int) -> list[np.ndarray]:
    return [chunked.act({}) for _ in range(count)]


class TestPopAndRefresh(unittest.TestCase):
    def test_pops_one_action_per_call_and_refreshes_at_the_horizon(self) -> None:
        policy = CountingPolicy()
        with ChunkedPolicy(policy, horizon=HORIZON) as chunked:
            actions = acting(chunked, HORIZON + 1)
        self.assertEqual(len(actions), HORIZON + 1)
        for action in actions:
            self.assertEqual(action.shape, (8,))
        self.assertTrue(all(float(action[0]) == 1.0 for action in actions[:HORIZON]))
        self.assertEqual(float(actions[-1][0]), 2.0)

    def test_returns_independent_actions(self) -> None:
        with ChunkedPolicy(CountingPolicy()) as chunked:
            first = chunked.act({})
            first[0] = 99.0
            second = chunked.act({})
        self.assertNotEqual(float(second[0]), 99.0)

    def test_accepts_a_plain_callable(self) -> None:
        calls = {"count": 0}

        def policy(observation: dict[str, Any]) -> np.ndarray:
            calls["count"] += 1
            return np.zeros((3, 8))

        with ChunkedPolicy(policy, horizon=3) as chunked:
            actions = acting(chunked, 3)
        self.assertEqual(len(actions), 3)
        self.assertGreaterEqual(calls["count"], 1)

    def test_truncates_a_chunk_to_the_horizon(self) -> None:
        policy = CountingPolicy(length=20)
        with ChunkedPolicy(policy, horizon=5, prefetch=False) as chunked:
            actions = acting(chunked, 6)
        self.assertEqual(float(actions[4][0]), 1.0)
        self.assertEqual(float(actions[5][0]), 2.0)
        self.assertEqual(policy.calls, 2)

    def test_accepts_a_short_chunk(self) -> None:
        policy = CountingPolicy(length=2)
        with ChunkedPolicy(policy, horizon=HORIZON, prefetch=False) as chunked:
            actions = acting(chunked, 5)
        self.assertEqual(policy.calls, 3)
        self.assertEqual(float(actions[-1][0]), 3.0)


class TestPrefetch(unittest.TestCase):
    def test_background_refresh_runs_while_the_chunk_is_consumed(self) -> None:
        policy = BlockingPolicy()
        with ChunkedPolicy(policy, horizon=HORIZON, prefetch=True) as chunked:
            acting(chunked, 8)
            self.assertTrue(policy.started.wait(5.0), "prefetch thread did not start")
            self.assertEqual(policy.calls, 2)
            policy.release.set()
            actions = acting(chunked, HORIZON - 8 + 1)
        self.assertEqual(policy.calls, 2)
        self.assertEqual(float(actions[-1][0]), 2.0)

    def test_prefetch_off_refreshes_inline(self) -> None:
        policy = CountingPolicy()
        with ChunkedPolicy(policy, horizon=HORIZON, prefetch=False) as chunked:
            acting(chunked, HORIZON)
            self.assertEqual(policy.calls, 1)
            chunked.act({})
            self.assertEqual(policy.calls, 2)

    def test_close_joins_the_prefetch_thread(self) -> None:
        policy = BlockingPolicy()
        chunked = ChunkedPolicy(policy, horizon=HORIZON)
        acting(chunked, 8)
        policy.release.set()
        chunked.close()
        self.assertFalse(any(thread.name == "threepio-prefetch" for thread in threading.enumerate()))
        self.assertFalse(chunked._pending is not None and chunked._pending.is_alive())


class TestValidation(unittest.TestCase):
    def assert_bad_policy_result(self, result: Any) -> None:
        with ChunkedPolicy(lambda observation: result) as chunked, self.assertRaises(threepio.ProtocolError):
            chunked.act({})

    def test_policy_result_must_be_a_two_dimensional_chunk(self) -> None:
        self.assert_bad_policy_result(np.zeros(8))
        self.assert_bad_policy_result(np.zeros((HORIZON, 7)))
        self.assert_bad_policy_result(np.zeros((0, 8)))

    def test_policy_result_must_be_finite(self) -> None:
        chunk = np.zeros((HORIZON, 8))
        chunk[0, 0] = np.nan
        self.assert_bad_policy_result(chunk)

    def test_policy_result_dict_needs_actions(self) -> None:
        self.assert_bad_policy_result({"not_actions": np.zeros((HORIZON, 8))})

    def test_horizon_must_be_a_positive_integer(self) -> None:
        for horizon in (0, -1, 2.5, True):
            with self.assertRaises(threepio.ProtocolError):
                ChunkedPolicy(CountingPolicy(), horizon=horizon)  # type: ignore[arg-type]

    def test_policy_must_be_callable(self) -> None:
        with self.assertRaises(threepio.ProtocolError):
            ChunkedPolicy(object())  # type: ignore[arg-type]

    def test_act_after_close_raises(self) -> None:
        chunked = ChunkedPolicy(CountingPolicy())
        chunked.close()
        with self.assertRaises(threepio.ThreepioError):
            chunked.act({})

    def test_close_is_idempotent(self) -> None:
        chunked = ChunkedPolicy(CountingPolicy())
        chunked.close()
        chunked.close()


if __name__ == "__main__":
    unittest.main()
