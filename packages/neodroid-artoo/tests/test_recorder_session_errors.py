"""Record_* request errors: codes, non-terminal behaviour, validation and guards."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from neodroid_protocol import dumps

from tests.recording_case import RecordingSessionCase
from tests.recording_doubles import disk_usage_gb
from tests.support import StationTestCase, receive_message

JOINT_ACTION = [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1]
EMPTY_SPACE = "artoo.recording.values.shutil.disk_usage"


class TestRecordStartErrors(RecordingSessionCase):
    async def test_record_start_requires_a_prior_reset(self) -> None:
        websocket = await self.connect()
        await websocket.send(
            dumps({"type": "record_start", "seq": 0, "dataset": "demo", "task": "t", "format": "v3.0"})
        )
        await self.expect_recording_error(websocket, "invalid_request", 0)
        self.assertEqual(self.writers.calls, [])
        self.assertFalse(self.recorder.active)
        await self.reset(websocket, 1)
        started = await self.record_start(websocket, 2)
        self.assertEqual(started["type"], "record_started")
        stopped = await self.record_stop(websocket, 3)
        self.assertEqual(stopped["data"]["frames"], 0)

    async def test_bad_record_start_fields_are_rejected_without_opening_a_writer(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        cases = (
            ({"seq": 1, "dataset": "demo", "task": "t"}, "invalid_request"),
            ({"seq": 2, "dataset": "demo", "format": "v3.0"}, "invalid_request"),
            ({"seq": 3, "task": "t", "format": "v3.0"}, "invalid_request"),
            ({"seq": 4, "dataset": 7, "task": "t", "format": "v3.0"}, "invalid_request"),
            ({"seq": 5, "dataset": "demo", "task": " ", "format": "v3.0"}, "invalid_request"),
            ({"seq": 6, "dataset": "../escape", "task": "t", "format": "v3.0"}, "invalid_request"),
            ({"seq": 7, "dataset": "demo", "task": "t", "format": "v1.0"}, "invalid_format"),
        )
        for payload, code in cases:
            with self.subTest(seq=payload["seq"]):
                await websocket.send(dumps({"type": "record_start", **payload}))
                await self.expect_recording_error(websocket, code, payload["seq"])
        self.assertEqual(self.writers.calls, [])
        self.assertFalse(self.recorder.active)
        observation = await self.step(websocket, 20, JOINT_ACTION)
        self.assertEqual(observation.data["tick"], 1)

    async def test_record_start_twice_is_already_recording_and_keeps_the_first_episode(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        await websocket.send(
            dumps({"type": "record_start", "seq": 2, "dataset": "other", "task": "t", "format": "v3.0"})
        )
        await self.expect_recording_error(websocket, "already_recording", 2)
        self.assertEqual(len(self.writers.writers), 1)
        await self.step(websocket, 3, JOINT_ACTION)
        stopped = await self.record_stop(websocket, 4, "success")
        self.assertEqual((stopped["data"]["dataset"], stopped["data"]["frames"]), ("demo", 1))

    async def test_format_mismatch_and_insufficient_space_leave_the_session_usable(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        meta = self.root / "other" / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text('{"codebase_version": "v2.1"}', encoding="utf-8")
        await websocket.send(
            dumps({"type": "record_start", "seq": 1, "dataset": "other", "task": "t", "format": "v3.0"})
        )
        await self.expect_recording_error(websocket, "format_mismatch", 1)
        with patch(EMPTY_SPACE, return_value=disk_usage_gb(0.0)):
            await websocket.send(
                dumps({"type": "record_start", "seq": 2, "dataset": "demo", "task": "t", "format": "v3.0"})
            )
            await self.expect_recording_error(websocket, "insufficient_space", 2)
        self.assertEqual(self.writers.calls, [])
        started = await self.record_start(websocket, 3, dataset="other", fmt="v2.1")
        self.assertEqual(started["data"]["format"], "v2.1")
        await self.step(websocket, 4, JOINT_ACTION)
        stopped = await self.record_stop(websocket, 5, "success")
        self.assertEqual(stopped["data"]["frames"], 1)


class TestRecordStopAndDiscardErrors(RecordingSessionCase):
    async def test_stop_and_discard_without_an_episode_are_not_recording(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await websocket.send(dumps({"type": "record_stop", "seq": 1, "outcome": "success"}))
        await self.expect_recording_error(websocket, "not_recording", 1)
        await websocket.send(dumps({"type": "record_discard", "seq": 2}))
        await self.expect_recording_error(websocket, "not_recording", 2)
        observation = await self.step(websocket, 3, JOINT_ACTION)
        self.assertEqual(observation.data["tick"], 1)

    async def test_bad_outcome_is_invalid_request_and_leaves_the_episode_active(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        await self.step(websocket, 2, JOINT_ACTION)
        await websocket.send(dumps({"type": "record_stop", "seq": 3}))
        await self.expect_recording_error(websocket, "invalid_request", 3)
        await websocket.send(dumps({"type": "record_stop", "seq": 4, "outcome": "maybe"}))
        await self.expect_recording_error(websocket, "invalid_request", 4)
        self.assertTrue(self.recorder.active)
        stopped = await self.record_stop(websocket, 5, "success")
        self.assertEqual(stopped["data"]["frames"], 1)

    async def test_discard_then_redo_and_stop_after_discard(self) -> None:
        websocket = await self.connect()
        await self.reset(websocket, 0)
        await self.record_start(websocket, 1)
        await self.step(websocket, 2, JOINT_ACTION)
        discarded = await self.record_discard(websocket, 3)
        self.assertEqual(discarded["data"], {"dataset": "demo", "format": "v3.0", "episode_index": 0})
        await websocket.send(dumps({"type": "record_discard", "seq": 4}))
        await self.expect_recording_error(websocket, "not_recording", 4)
        await websocket.send(dumps({"type": "record_stop", "seq": 5, "outcome": "success"}))
        await self.expect_recording_error(websocket, "not_recording", 5)
        self.assertFalse(self.recorder.active)


class TestRecordingUnavailable(StationTestCase):
    async def test_record_requests_on_the_mock_are_invalid_request_and_keep_the_session(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        messages = (
            {"type": "record_start", "dataset": "demo", "task": "t", "format": "v3.0"},
            {"type": "record_stop", "outcome": "success"},
            {"type": "record_discard"},
        )
        for seq, message in enumerate(messages, start=1):
            with self.subTest(kind=message["type"]):
                await websocket.send(dumps({"seq": seq, **message}))
                reply = await receive_message(websocket)
                self.assertEqual(reply["type"], "recording_error")
                self.assertEqual(reply["code"], "invalid_request")
                self.assertEqual(reply["request_seq"], seq)
                self.assertIn("not available", reply["message"])
        observation = await self.step(websocket, 10, [0.0] * 8)
        self.assertEqual(observation.data["tick"], 1)
        spec = await self.spec(websocket, 11)
        self.assertEqual(spec["data"]["recording"], {"active": False, "dataset": None, "format": None})


if __name__ == "__main__":
    unittest.main()
