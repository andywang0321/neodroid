"""Session recording happy paths: both action modes, hold, discard/redo, spec."""

from __future__ import annotations

import unittest

import numpy as np
from neodroid_protocol import dumps

from tests.recording_case import RecordingSessionCase

JOINT_ACTIONS = (
    [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1],
    [0.0, -0.4, 0.1, 0.0, 0.0, 0.0, 0.0, 0.3],
    [0.5, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.7],
    [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5],
)
CARTESIAN_ACTIONS = (
    [0.5, -0.25, 0.0, 0.0, 0.0, 0.0, 0.6],
    [-0.4, 0.2, 0.1, 0.5, 0.0, 0.0, 0.2],
)
CARTESIAN_CANONICAL = (
    [0.025, -0.0125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6],
    [-0.02, 0.01, 0.005, 0.0, 0.0, 0.0, 0.0, 0.2],
)
INACTIVE = {"active": False, "dataset": None, "format": None}


class TestRecordingLifecycle(RecordingSessionCase):
    async def test_record_started_reports_the_episode_and_captures_the_pending_observation(self) -> None:
        websocket = await self.connect()
        before = await self.spec(websocket, 0)
        self.assertEqual(before["data"]["recording"], INACTIVE)
        await self.reset(websocket, 0)
        self.assertEqual(self.station.record_reads, 0)
        started = await self.record_start(websocket, 1)
        self.assertEqual((started["type"], started["request_seq"]), ("record_started", 1))
        self.assertEqual(
            started["data"],
            {"dataset": "demo", "format": "v3.0", "task": "pick up the block", "episode_index": 0},
        )
        self.assertEqual(self.station.record_reads, 1)
        self.assertEqual(self.writers.last.active_task, "pick up the block")
        active = await self.spec(websocket, 2)
        self.assertEqual(active["data"]["recording"], {"active": True, "dataset": "demo", "format": "v3.0"})

    async def test_record_stop_reports_the_episode_and_returns_to_inactive(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        await self.step(websocket, 3, JOINT_ACTIONS[0])
        self.assertEqual(self.station.record_reads, 2)
        stopped = await self.record_stop(websocket, 4, "success")
        self.assertEqual((stopped["type"], stopped["request_seq"]), ("record_stopped", 4))
        self.assertEqual(
            stopped["data"],
            {
                "dataset": "demo",
                "format": "v3.0",
                "episode_index": 0,
                "outcome": "success",
                "success": 1.0,
                "frames": 1,
            },
        )
        self.assertIsInstance(stopped["data"]["success"], float)
        inactive = await self.spec(websocket, 5)
        self.assertEqual(inactive["data"]["recording"], INACTIVE)
        episode = self.writers.last.episodes[0]
        self.assertTrue(episode.success)
        self.assertEqual(len(episode.frames), 1)
        self.assertEqual(episode.frames[0].tick, 0)
        self.assertGreater(episode.frames[0].t_capture_ns, 0)
        self.assertGreater(episode.frames[0].t_apply_ns, 0)


class TestJointRecording(RecordingSessionCase):
    def _assert_joint_frame(self, frame: object, index: int, observations: list[object]) -> None:
        action = JOINT_ACTIONS[index]
        self.assertEqual(frame.raw_action, tuple(action))
        expected = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] if index == 3 else action
        np.testing.assert_allclose(frame.action, expected, rtol=0, atol=1e-6)
        self.assertEqual(frame.action_mode, "joint_velocity")
        self.assertEqual(frame.warnings, ())
        self.assertEqual(frame.tick, observations[index].data["tick"])
        values = observations[index].data["values"]
        np.testing.assert_allclose(
            frame.observation["joint_position"], values["observation/joint_position"], rtol=0, atol=1e-5
        )
        np.testing.assert_allclose(
            frame.observation["gripper_position"], values["observation/gripper_position"], rtol=0, atol=1e-5
        )
        if index > 0:
            self.assertEqual(frame.t_capture_ns, observations[index].data["t_capture_ns"])
        else:
            self.assertGreater(frame.t_capture_ns, observations[0].data["t_capture_ns"])
        image = frame.images["observation/wrist_image_left"]
        self.assertEqual((image.shape, image.dtype), ((72, 128, 3), np.uint8))
        self.assertEqual(int(image[0, 0, 0]), 101 + index)

    async def test_four_joint_steps_record_observations_and_actions_in_order(self) -> None:
        websocket = await self.connect()
        observations = [await self.reset(websocket, 0)]
        started = await self.record_start(websocket, 1)
        self.assertEqual(started["type"], "record_started")
        for index, action in enumerate(JOINT_ACTIONS):
            observations.append(await self.step(websocket, 2 + index, action))
        stopped = await self.record_stop(websocket, 10, "success")
        self.assertEqual(stopped["data"]["frames"], 4)
        episode = self.writers.last.episodes[0]
        self.assertTrue(episode.success)
        self.assertEqual([frame.tick for frame in episode.frames], [0, 1, 2, 3])
        for index, frame in enumerate(episode.frames):
            self._assert_joint_frame(frame, index, observations)
        self.assertEqual(self.station.record_reads, 5)
        self.assertGreater(episode.frames[0].t_apply_ns, 0)
        self.assertLessEqual(episode.frames[0].t_apply_ns, episode.frames[0].t_capture_ns + 10**9)


class TestCartesianRecording(RecordingSessionCase):
    async def test_cartesian_steps_record_the_canonical_joint_action_and_failure_outcome(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        for index, action in enumerate(CARTESIAN_ACTIONS):
            await self.step(websocket, 2 + index, action, mode="cartesian_velocity")
        stopped = await self.record_stop(websocket, 5, "failure")
        self.assertEqual(stopped["data"]["outcome"], "failure")
        self.assertEqual(stopped["data"]["success"], 0.0)
        self.assertEqual(stopped["data"]["frames"], 2)
        episode = self.writers.last.episodes[0]
        self.assertFalse(episode.success)
        for frame, action, canonical in zip(episode.frames, CARTESIAN_ACTIONS, CARTESIAN_CANONICAL):
            self.assertEqual(frame.action_mode, "cartesian_velocity")
            self.assertEqual(frame.raw_action, tuple(action))
            self.assertEqual(len(frame.raw_action), 7)
            np.testing.assert_allclose(frame.action, canonical, rtol=0, atol=1e-6)
            self.assertEqual(frame.action.shape, (8,))

    async def test_ik_failure_warning_is_reported_and_recorded(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        self.station.ik_failure = True
        observation = await self.step(websocket, 2, CARTESIAN_ACTIONS[0], mode="cartesian_velocity")
        self.assertIn("ik_failure", observation.data["warnings"])
        self.station.ik_failure = False
        stopped = await self.record_stop(websocket, 3, "success")
        self.assertEqual(stopped["data"]["frames"], 1)
        frame = self.writers.last.episodes[0].frames[0]
        self.assertEqual(frame.action_mode, "cartesian_velocity")
        self.assertEqual(frame.raw_action, tuple(CARTESIAN_ACTIONS[0]))
        self.assertIn("ik_failure", frame.warnings)
        np.testing.assert_allclose(frame.action, [0.0] * 7 + [0.25])


class TestHoldAndDiscard(RecordingSessionCase):
    async def test_a_hold_is_recorded_as_zero_joint_velocity_with_the_measured_gripper(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        await self.step(websocket, 2, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4])
        hold = await self.step(websocket, 3, None)
        self.assertEqual(hold.data["tick"], 2)
        stopped = await self.record_stop(websocket, 4, "success")
        self.assertEqual(stopped["data"]["frames"], 2)
        frames = self.writers.last.episodes[0].frames
        hold_frame = frames[1]
        self.assertEqual(hold_frame.tick, 1)
        self.assertEqual(hold_frame.action_mode, "joint_velocity")
        np.testing.assert_allclose(hold_frame.action, [0.0] * 7 + [0.4])
        self.assertEqual(hold_frame.raw_action, (0.0,) * 7 + (0.4,))

    async def test_discard_drops_the_episode_and_a_redo_starts_a_fresh_one(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        await self.step(websocket, 2, JOINT_ACTIONS[0])
        discarded = await self.record_discard(websocket, 3)
        self.assertEqual((discarded["type"], discarded["request_seq"]), ("record_discarded", 3))
        self.assertEqual(discarded["data"], {"dataset": "demo", "format": "v3.0", "episode_index": 0})
        self.assertEqual(self.writers.last.discarded, [0])
        self.assertEqual(self.writers.last.episodes, [])
        self.assertFalse(self.recorder.active)
        await websocket.send(dumps({"type": "record_stop", "seq": 4, "outcome": "success"}))
        await self.expect_recording_error(websocket, "not_recording", 4)
        restarted = await self.record_start(websocket, 5)
        self.assertEqual(restarted["type"], "record_started")
        self.assertEqual(len(self.writers.writers), 2)
        await self.step(websocket, 6, JOINT_ACTIONS[1])
        stopped = await self.record_stop(websocket, 7, "success")
        self.assertEqual(stopped["data"]["frames"], 1)
        self.assertEqual(len(self.writers.last.episodes), 1)
        self.assertTrue(self.writers.last.episodes[0].success)
        self.assertEqual(len(self.completed_episodes()), 1)


if __name__ == "__main__":
    unittest.main()
