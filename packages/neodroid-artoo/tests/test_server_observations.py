"""Observations, cadence, and spec response (contract §4, §7, §11)."""

from __future__ import annotations

import asyncio
import math
from typing import Any

from tests.support import StationTestCase

ZERO_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
N_STEPS = 20
OBSERVATION_KEYS = [
    "observation/joint_position",
    "observation/joint_velocity",
    "observation/gripper_position",
    "observation/joint_target",
]
CAMERA_KEYS = ["observation/wrist_image_left", "observation/exterior_image_1_left"]


def _assert_finite(test: StationTestCase, value: float, label: str) -> None:
    test.assertTrue(math.isfinite(value), f"{label} is not finite: {value!r}")


class TestResetObservation(StationTestCase):
    async def test_reset_returns_tick_zero_with_no_previous_action(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        observation = await self.reset(websocket)
        self.assertEqual(observation.message["type"], "observation")
        self.assertEqual(observation.message["request_seq"], 0)
        self.assertEqual(observation.data["tick"], 0)
        self.assertIsNone(observation.data["prev_action"])
        self.assertEqual(observation.data["dt_ns"], 0)

    async def test_reset_carries_values_in_manifest_order(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        observation = await self.reset(websocket)
        self.assertEqual(list(observation.data["values"]), OBSERVATION_KEYS)
        self.assertEqual(len(observation.data["values"]["observation/joint_position"]), 7)
        self.assertEqual(len(observation.data["values"]["observation/gripper_position"]), 1)

    async def test_reset_carries_two_image_frames(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        observation = await self.reset(websocket)
        entries = observation.data["images"]
        self.assertEqual([entry["key"] for entry in entries], CAMERA_KEYS)
        for entry, header in zip(entries, observation.frames):
            self.assertEqual(header.key, entry["key"])
            self.assertEqual(header.obs_seq, 0)
            self.assertEqual((header.width, header.height), (320, 180))
            self.assertEqual(entry["encoding"], "rgb8")
            self.assertEqual(entry["bytes"], 320 * 180 * 3)
            self.assertEqual(len(observation.images[header.key]), entry["bytes"])
            self.assertEqual(header.t_capture_ns, entry["t_capture_ns"])
        self.assertEqual(len(observation.frames), len(CAMERA_KEYS))


class TestStepObservations(StationTestCase):
    async def test_twenty_steps_increment_the_tick_by_one(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        reset = await self.reset(websocket)
        ticks = [reset.data["tick"]]
        for tick in range(1, N_STEPS + 1):
            observation = await self.step(websocket, tick, ZERO_ACTION)
            ticks.append(observation.data["tick"])
        self.assertEqual(ticks, list(range(N_STEPS + 1)))

    async def test_step_observation_shape(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        observation = await self.step(websocket, 1, [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(observation.data["tick"], 1)
        self.assertGreater(observation.data["dt_ns"], 0)
        self.assertEqual(observation.data["prev_action"]["seq"], 1)
        self.assertGreater(observation.data["prev_action"]["t_apply_ns"], 0)
        self.assertEqual(observation.data["warnings"], [])
        self.assertEqual(len(observation.frames), len(CAMERA_KEYS))

    async def test_action_moves_the_joint_positions(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        observation = await self.step(websocket, 1, [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertGreater(observation.data["values"]["observation/joint_position"][0], 0.0)
        self.assertEqual(observation.data["values"]["observation/gripper_position"], [1.0])

    async def test_observations_deliver_the_joint_target_to_the_client(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        reset = await self.reset(websocket)
        values = reset.data["values"]
        self.assertEqual(len(values["observation/joint_target"]), 7)
        self.assertEqual(values["observation/joint_target"], values["observation/joint_position"])
        after = await self.step(websocket, 1, [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        step_values = after.data["values"]
        self.assertEqual(step_values["observation/joint_target"], step_values["observation/joint_position"])

    async def test_null_action_holds_the_pose(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        reset = await self.reset(websocket)
        first = await self.step(websocket, 1, None)
        second = await self.step(websocket, 2, None)
        pose = reset.data["values"]["observation/joint_position"]
        self.assertEqual(first.data["values"]["observation/joint_position"], pose)
        self.assertEqual(second.data["values"]["observation/joint_position"], pose)

    async def test_reset_restarts_the_tick_counter(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        for tick in range(1, 4):
            await self.step(websocket, tick, ZERO_ACTION)
        observation = await self.reset(websocket, seq=4)
        self.assertEqual(observation.data["tick"], 0)
        self.assertIsNone(observation.data["prev_action"])


class TestCadence(StationTestCase):
    async def test_early_step_waits_for_its_deadline(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        period_s = 1.0 / self.rate_hz
        started = asyncio.get_running_loop().time()
        observation = await self.step(websocket, 1, ZERO_ACTION)
        elapsed = asyncio.get_running_loop().time() - started
        self.assertEqual(observation.data["tick"], 1)
        self.assertGreaterEqual(elapsed, period_s * 0.5)

    async def test_late_step_warns_and_is_counted(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        await asyncio.sleep(2.5 / self.rate_hz)
        observation = await self.step(websocket, 1, ZERO_ACTION)
        self.assertEqual([status["type"] for status in observation.statuses], ["status"])
        self.assertEqual(observation.statuses[0]["code"], "late_action")
        self.assertEqual(observation.statuses[0]["level"], "warning")
        self.assertEqual(observation.data["warnings"], ["late_action"])
        spec = await self.spec(websocket, 2)
        self.assertEqual(spec["data"]["late_actions"], 1)


class TestSpecResponse(StationTestCase):
    async def test_spec_fields_are_present_and_finite(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        for tick in range(1, N_STEPS + 1):
            await self.step(websocket, tick, ZERO_ACTION)
        spec = await self.spec(websocket, N_STEPS + 1)
        self.assertEqual(spec["type"], "spec_response")
        self.assertEqual(spec["request_seq"], N_STEPS + 1)
        self._check_spec_data(spec["data"])

    def _check_spec_data(self, data: dict[str, Any]) -> None:
        self.assertEqual(
            set(data),
            {
                "control_rate_hz",
                "achieved_rate_hz",
                "n_ticks",
                "late_actions",
                "action_normalizations",
                "tick_jitter_ms",
                "cadence",
                "lifecycle",
                "recording",
                "build",
            },
        )
        self.assertEqual(data["control_rate_hz"], self.rate_hz)
        self.assertEqual(data["cadence"], "clock")
        self.assertEqual(data["n_ticks"], N_STEPS)
        _assert_finite(self, data["achieved_rate_hz"], "achieved_rate_hz")
        self.assertGreater(data["achieved_rate_hz"], 0.0)
        _assert_finite(self, data["tick_jitter_ms"], "tick_jitter_ms")
        self.assertGreaterEqual(data["tick_jitter_ms"], 0.0)
        self.assertGreaterEqual(data["late_actions"], 0)
        self.assertEqual(data["action_normalizations"], 0)
        self.assertEqual(data["recording"], {"active": False, "dataset": None, "format": None})
        self.assertEqual(data["build"]["protocol"], "2.0")
        self.assertIn("artoo", data["build"])

    async def test_spec_counts_action_normalizations(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        await self.step(websocket, 1, [2.0] * 8)
        await self.step(websocket, 2, [0.5] * 8)
        spec = await self.spec(websocket, 3)
        self.assertEqual(spec["data"]["action_normalizations"], 1)

    async def test_spec_before_any_reset_reports_zero_ticks(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        spec = await self.spec(websocket, 0)
        self.assertEqual(spec["data"]["n_ticks"], 0)
        self.assertEqual(spec["data"]["achieved_rate_hz"], 0.0)
