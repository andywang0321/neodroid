"""Auto-abort paths: reset, hardware fault, timeout, close and disconnect commit success=0."""

from __future__ import annotations

import unittest

from artoo.hardware.contract import HardwareFault
from neodroid_protocol import dumps
from websockets.exceptions import ConnectionClosed

from tests.recording_case import RecordingSessionCase
from tests.support import receive_message

JOINT_ACTION = [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1]


class TestRecordingAbort(RecordingSessionCase):
    async def test_reset_while_recording_aborts_then_resets_and_can_record_again(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        await self.step(websocket, 2, JOINT_ACTION)
        await self.step(websocket, 3, JOINT_ACTION)
        observation = await self.reset(websocket, 4)
        self.assertEqual(observation.data["tick"], 0)
        self.assertFalse(self.recorder.active)
        first = self.writers.writers[0]
        self.assertFalse(first.episodes[0].success)
        self.assertEqual(len(first.episodes[0].frames), 2)
        self.assertTrue(first.closed)
        restarted = await self.record_start(websocket, 5)
        self.assertEqual(restarted["type"], "record_started")
        await self.step(websocket, 6, JOINT_ACTION)
        stopped = await self.record_stop(websocket, 7, "success")
        self.assertEqual(stopped["data"]["frames"], 1)
        self.assertEqual(len(self.completed_episodes()), 2)
        self.assertTrue(self.writers.writers[1].episodes[0].success)

    async def test_observe_fault_while_recording_aborts_and_ends_the_session(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        await self.step(websocket, 2, JOINT_ACTION)
        self.station.observe_fault = HardwareFault("camera", "camera read failed")
        await websocket.send(dumps({"type": "step", "seq": 3, "action": JOINT_ACTION}))
        error = await self.expect_error(websocket, "hardware_fault", recoverable=True)
        self.assertIn("camera read failed", error["message"])
        with self.assertRaises(ConnectionClosed):
            await websocket.recv()
        episode = self.writers.last.episodes[0]
        self.assertFalse(episode.success)
        self.assertEqual(len(episode.frames), 2)
        self.assertTrue(self.writers.last.closed)
        self.assertFalse(self.recorder.active)

    async def test_record_images_fault_during_an_observation_aborts_and_ends_the_session(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        self.station.record_fault = HardwareFault("camera", "record frame failed")
        await websocket.send(dumps({"type": "step", "seq": 2, "action": JOINT_ACTION}))
        await self.expect_error(websocket, "hardware_fault", recoverable=True)
        with self.assertRaises(ConnectionClosed):
            await websocket.recv()
        episode = self.writers.last.episodes[0]
        self.assertFalse(episode.success)
        self.assertEqual(len(episode.frames), 1)
        self.assertTrue(self.writers.last.closed)
        self.assertFalse(self.recorder.active)

    async def test_record_start_capture_fault_aborts_the_episode_and_ends_the_session(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        self.station.record_fault = HardwareFault("camera", "record frame failed")
        await websocket.send(
            dumps({"type": "record_start", "seq": 1, "dataset": "demo", "task": "t", "format": "v3.0"})
        )
        await self.expect_error(websocket, "hardware_fault", recoverable=True)
        with self.assertRaises(ConnectionClosed):
            await websocket.recv()
        episode = self.writers.last.episodes[0]
        self.assertFalse(episode.success)
        self.assertEqual(episode.frames, [])
        self.assertTrue(self.writers.last.closed)
        self.assertFalse(self.recorder.active)

    async def test_connection_close_while_recording_commits_an_aborted_episode(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        await self.step(websocket, 2, JOINT_ACTION)
        await websocket.close()
        await self.wait_until(lambda: bool(self.writers.last.episodes))
        episode = self.writers.last.episodes[0]
        self.assertFalse(episode.success)
        self.assertEqual(len(episode.frames), 1)
        self.assertTrue(self.writers.last.closed)
        self.assertFalse(self.recorder.active)

    async def test_close_message_while_recording_commits_an_aborted_episode(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        await self.step(websocket, 2, JOINT_ACTION)
        await websocket.send(dumps({"type": "close"}))
        reply = await receive_message(websocket)
        self.assertEqual(reply["type"], "closed")
        await self.wait_until(lambda: bool(self.writers.last.episodes))
        self.assertFalse(self.writers.last.episodes[0].success)
        self.assertFalse(self.recorder.active)

    async def test_disconnect_right_after_record_start_aborts_with_zero_frames(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        await websocket.close()
        await self.wait_until(lambda: bool(self.writers.last.episodes))
        episode = self.writers.last.episodes[0]
        self.assertFalse(episode.success)
        self.assertEqual(episode.frames, [])

    async def test_cleanup_does_not_raise_when_every_abort_writer_call_fails(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        await self.step(websocket, 2, JOINT_ACTION)
        writer = self.writers.last
        writer.finish_error = RuntimeError("finish failed")
        writer.discard_error = RuntimeError("discard failed")
        writer.close_error = RuntimeError("close failed")
        await websocket.send(dumps({"type": "close"}))
        reply = await receive_message(websocket)
        self.assertEqual(reply["type"], "closed")
        await self.wait_until(lambda: not self.recorder.active)
        self.assertFalse(self.recorder.active)


class TestRecordingTimeout(RecordingSessionCase):
    rate_hz = 100.0
    action_timeout_s = 0.15

    async def test_silence_after_record_start_times_out_and_aborts(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        await self.step(websocket, 2, JOINT_ACTION)
        error = await self.expect_error(websocket, "action_timeout")
        self.assertIn("0.15", error["message"])
        await self.wait_until(lambda: bool(self.writers.last.episodes))
        episode = self.writers.last.episodes[0]
        self.assertFalse(episode.success)
        self.assertEqual(len(episode.frames), 1)
        self.assertTrue(self.writers.last.closed)
        self.assertFalse(self.recorder.active)


if __name__ == "__main__":
    unittest.main()
