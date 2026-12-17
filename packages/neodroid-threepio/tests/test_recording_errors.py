"""Recording failures: recording_error replies, malformed replies and state misuse."""

from __future__ import annotations

import unittest

import threepio
from neodroid_protocol.codec import dumps

from . import recording_support as rec
from . import support


def reset_script(*replies: str) -> list[str | bytes]:
    return [support.welcome_message(), *support.observation_script(0, tick=0), *replies]


class TestRecordingWireErrors(unittest.TestCase):
    def test_start_recording_error_does_not_close_the_session(self) -> None:
        script = reset_script(
            rec.recording_error_message(1, "dataset_error", "disk full"),
            *support.observation_script(2, tick=0),
        )
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            with self.assertRaises(threepio.RecordingError) as caught:
                robot.start_recording(rec.DATASET, rec.TASK)
            self.assertEqual((caught.exception.code, caught.exception.message), ("dataset_error", "disk full"))
            self.assertIsNone(robot.active_recording)
            self.assertEqual(robot.reset()["neodroid/tick"], 0)
            self.assertFalse(transport.closed)
            self.assertEqual(robot.active_recording, None)

    def test_every_recording_error_code_maps_to_recording_error(self) -> None:
        codes = (
            "invalid_request",
            "not_recording",
            "already_recording",
            "invalid_format",
            "format_mismatch",
            "dataset_error",
            "insufficient_space",
        )
        for code in codes:
            with self.subTest(code=code):
                script = reset_script(rec.recording_error_message(1, code, "refused"))
                transport = support.ScriptedTransport(script)
                with support.make_robot(transport) as robot:
                    robot.reset()
                    with self.assertRaises(threepio.RecordingError) as caught:
                        robot.start_recording(rec.DATASET, rec.TASK)
                    self.assertEqual(caught.exception.code, code)
                    self.assertEqual(caught.exception.message, "refused")
                    self.assertTrue(caught.exception.recoverable)

    def test_stop_recording_error_keeps_the_handle_active_for_a_retry(self) -> None:
        script = reset_script(
            rec.record_started_message(1),
            rec.recording_error_message(2, "dataset_error", "flush failed"),
            rec.record_stopped_message(3, frames=1),
        )
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            handle = robot.start_recording(rec.DATASET, rec.TASK)
            with self.assertRaises(threepio.RecordingError) as caught:
                robot.stop_recording()
            self.assertEqual(caught.exception.code, "dataset_error")
            self.assertTrue(handle.active)
            data = robot.stop_recording()
        self.assertEqual(transport.sent_messages[4]["seq"], 3)
        self.assertEqual(data["frames"], 1)
        self.assertFalse(handle.active)

    def test_discard_recording_error_keeps_the_handle_active_for_a_retry(self) -> None:
        script = reset_script(
            rec.record_started_message(1),
            rec.recording_error_message(2, "dataset_error", "busy"),
            rec.record_discarded_message(3),
        )
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            handle = robot.start_recording(rec.DATASET, rec.TASK)
            with self.assertRaises(threepio.RecordingError):
                robot.discard_recording()
            self.assertTrue(handle.active)
            robot.discard_recording()
        self.assertFalse(handle.active)


class TestMalformedRecordingReplies(unittest.TestCase):
    def test_record_started_must_answer_the_start_request(self) -> None:
        transport = support.ScriptedTransport(reset_script(rec.record_started_message(9)))
        with support.make_robot(transport) as robot:
            robot.reset()
            with self.assertRaises(threepio.ProtocolError):
                robot.start_recording(rec.DATASET, rec.TASK)
            self.assertIsNone(robot.active_recording)

    def test_record_started_must_carry_every_episode_field(self) -> None:
        for field in ("dataset", "format", "task", "episode_index"):
            with self.subTest(field=field):
                reply = rec.record_started_message(1, **{field: None})
                transport = support.ScriptedTransport(reset_script(reply))
                with support.make_robot(transport) as robot:
                    robot.reset()
                    with self.assertRaises(threepio.ProtocolError):
                        robot.start_recording(rec.DATASET, rec.TASK)
                    self.assertIsNone(robot.active_recording)

    def test_record_stopped_validates_its_fields(self) -> None:
        bad_replies = (
            rec.record_stopped_message(2, outcome="maybe"),
            rec.record_stopped_message(2, success="1.0"),
            rec.record_stopped_message(2, frames=-1),
            rec.record_stopped_message(2, episode_index=-1),
        )
        for reply in bad_replies:
            with self.subTest(reply=reply):
                script = reset_script(rec.record_started_message(1), reply)
                transport = support.ScriptedTransport(script)
                with support.make_robot(transport) as robot:
                    robot.reset()
                    handle = robot.start_recording(rec.DATASET, rec.TASK)
                    with self.assertRaises(threepio.ProtocolError):
                        robot.stop_recording()
                    self.assertTrue(handle.active)

    def test_record_discarded_validates_its_fields(self) -> None:
        script = reset_script(
            rec.record_started_message(1),
            rec.record_discarded_message(2, dataset=None),
        )
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            handle = robot.start_recording(rec.DATASET, rec.TASK)
            with self.assertRaises(threepio.ProtocolError):
                robot.discard_recording()
            self.assertTrue(handle.active)

    def test_a_reply_of_the_wrong_kind_is_a_protocol_error(self) -> None:
        transport = support.ScriptedTransport(reset_script(rec.record_stopped_message(1)))
        with support.make_robot(transport) as robot:
            robot.reset()
            with self.assertRaises(threepio.ProtocolError):
                robot.start_recording(rec.DATASET, rec.TASK)
            self.assertIsNone(robot.active_recording)

    def test_a_malformed_recording_error_reply_is_a_protocol_error(self) -> None:
        malformed = dumps({"type": "recording_error", "code": "dataset_error", "message": "no seq"})
        transport = support.ScriptedTransport(reset_script(malformed))
        with support.make_robot(transport) as robot:
            robot.reset()
            with self.assertRaises(threepio.ProtocolError):
                robot.start_recording(rec.DATASET, rec.TASK)


class TestRecordingState(unittest.TestCase):
    def test_start_while_recording_is_rejected_without_sending(self) -> None:
        transport = support.ScriptedTransport(reset_script(rec.record_started_message(1)))
        with support.make_robot(transport) as robot:
            robot.reset()
            robot.start_recording(rec.DATASET, rec.TASK)
            sent = len(transport.sent)
            with self.assertRaises(threepio.RecordingError) as caught:
                robot.start_recording(rec.DATASET, rec.TASK)
            self.assertEqual(caught.exception.code, "already_recording")
            self.assertEqual(len(transport.sent), sent)

    def test_stop_or_discard_without_a_recording_is_rejected_without_sending(self) -> None:
        transport = support.ScriptedTransport([support.welcome_message()])
        with support.make_robot(transport) as robot:
            for call in (robot.stop_recording, robot.discard_recording):
                with self.assertRaises(threepio.RecordingError) as caught:
                    call()
                self.assertEqual(caught.exception.code, "not_recording")
        self.assertEqual([message["type"] for message in transport.sent_messages], ["hello", "close"])

    def test_not_recording_error_clears_a_stale_handle(self) -> None:
        script = reset_script(
            rec.record_started_message(1),
            rec.recording_error_message(2, "not_recording", "the episode was aborted"),
            rec.record_started_message(3, episode_index=1),
            rec.record_stopped_message(4, episode_index=1, frames=1),
        )
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            stale = robot.start_recording(rec.DATASET, rec.TASK)
            with self.assertRaises(threepio.RecordingError) as caught:
                robot.stop_recording()
            self.assertEqual(caught.exception.code, "not_recording")
            self.assertFalse(stale.active)
            self.assertIsNone(robot.active_recording)
            fresh = robot.start_recording(rec.DATASET, rec.TASK)
            fresh.stop()
        self.assertEqual((transport.sent_messages[4]["type"], transport.sent_messages[4]["seq"]), ("record_start", 3))

    def test_not_recording_error_on_discard_clears_the_handle(self) -> None:
        script = reset_script(
            rec.record_started_message(1),
            rec.recording_error_message(2, "not_recording", "lost"),
        )
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            handle = robot.start_recording(rec.DATASET, rec.TASK)
            with self.assertRaises(threepio.RecordingError):
                robot.discard_recording()
            self.assertFalse(handle.active)
            self.assertIsNone(robot.active_recording)

    def test_a_stale_handle_cannot_stop_a_new_recording(self) -> None:
        script = reset_script(
            rec.record_started_message(1, episode_index=0),
            rec.record_discarded_message(2, episode_index=0),
            rec.record_started_message(3, episode_index=1),
            rec.record_stopped_message(4, episode_index=1, frames=1),
        )
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            first = robot.start_recording(rec.DATASET, rec.TASK)
            robot.discard_recording()
            second = robot.start_recording(rec.DATASET, rec.TASK)
            sent = len(transport.sent)
            with self.assertRaises(threepio.RecordingError):
                first.stop()
            self.assertEqual(len(transport.sent), sent)
            second.stop()
        stops = [message for message in transport.sent_messages if message["type"] == "record_stop"]
        self.assertEqual([message["seq"] for message in stops], [4])

    def test_reset_aborts_the_active_handle(self) -> None:
        script = [
            support.welcome_message(),
            *support.observation_script(0, tick=0),
            rec.record_started_message(1),
            *support.observation_script(2, tick=0),
        ]
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            handle = robot.start_recording(rec.DATASET, rec.TASK)
            robot.reset()
            self.assertFalse(handle.active)
            self.assertIsNone(robot.active_recording)
            with self.assertRaises(threepio.RecordingError):
                robot.stop_recording()
        self.assertNotIn("record_stop", [message["type"] for message in transport.sent_messages])


if __name__ == "__main__":
    unittest.main()
