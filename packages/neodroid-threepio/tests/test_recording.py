"""Recording control: record_start/stop/discard, handles and the context manager."""

from __future__ import annotations

import unittest

import threepio

from . import recording_support as rec
from . import support


def reset_script(*replies: str) -> list[str | bytes]:
    return [support.welcome_message(), *support.observation_script(0, tick=0), *replies]


class TestStartRecording(unittest.TestCase):
    def test_start_recording_sends_the_request_and_returns_a_handle(self) -> None:
        transport = support.ScriptedTransport(reset_script(rec.record_started_message(1, format="v2.1")))
        with support.make_robot(transport) as robot:
            robot.reset()
            handle = robot.start_recording(rec.DATASET, rec.TASK, format="v2.1")
            self.assertTrue(handle.active)
            self.assertIs(robot.active_recording, handle)
        self.assertEqual(
            transport.sent_messages[2],
            {"type": "record_start", "seq": 1, "dataset": rec.DATASET, "task": rec.TASK, "format": "v2.1"},
        )
        self.assertEqual((handle.dataset, handle.task, handle.format), (rec.DATASET, rec.TASK, "v2.1"))
        self.assertEqual(handle.episode_index, 0)
        self.assertFalse(handle.active)

    def test_start_recording_defaults_to_the_v3_format(self) -> None:
        transport = support.ScriptedTransport(reset_script(rec.record_started_message(1)))
        with support.make_robot(transport) as robot:
            robot.reset()
            handle = robot.start_recording(rec.DATASET, rec.TASK)
        self.assertEqual(transport.sent_messages[2]["format"], "v3.0")
        self.assertEqual(handle.format, "v3.0")

    def test_explicit_handle_stop_commits_the_episode(self) -> None:
        script = reset_script(rec.record_started_message(1), rec.record_stopped_message(2, frames=2))
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            handle = robot.start_recording(rec.DATASET, rec.TASK)
            data = handle.stop()
            self.assertFalse(handle.active)
            self.assertIsNone(robot.active_recording)
        self.assertEqual(transport.sent_messages[3], {"type": "record_stop", "seq": 2, "outcome": "success"})
        self.assertEqual(data["dataset"], rec.DATASET)
        self.assertEqual(data["outcome"], "success")
        self.assertEqual(data["success"], 1.0)
        self.assertEqual(data["frames"], 2)

    def test_stop_recording_failure_sends_the_failure_outcome(self) -> None:
        reply = rec.record_stopped_message(2, outcome="failure", success=0.0, frames=1)
        transport = support.ScriptedTransport(reset_script(rec.record_started_message(1), reply))
        with support.make_robot(transport) as robot:
            robot.reset()
            robot.start_recording(rec.DATASET, rec.TASK)
            data = robot.stop_recording(success=False)
        self.assertEqual(transport.sent_messages[3], {"type": "record_stop", "seq": 2, "outcome": "failure"})
        self.assertEqual(data["outcome"], "failure")
        self.assertEqual(data["success"], 0.0)

    def test_stop_recording_requires_a_boolean_outcome(self) -> None:
        transport = support.ScriptedTransport(reset_script(rec.record_started_message(1)))
        with support.make_robot(transport) as robot:
            robot.reset()
            robot.start_recording(rec.DATASET, rec.TASK)
            with self.assertRaises(threepio.ProtocolError):
                robot.stop_recording(success=1)  # type: ignore[arg-type]
            self.assertIsNotNone(robot.active_recording)
        self.assertNotIn("record_stop", [message["type"] for message in transport.sent_messages])

    def test_start_recording_rejects_empty_arguments_before_send(self) -> None:
        transport = support.ScriptedTransport([support.welcome_message()])
        with support.make_robot(transport) as robot:
            for args in (("", rec.TASK, "v3.0"), (rec.DATASET, "", "v3.0"), (rec.DATASET, rec.TASK, "")):
                with self.subTest(args=args), self.assertRaises(threepio.ProtocolError):
                    robot.start_recording(*args)
        self.assertEqual([message["type"] for message in transport.sent_messages], ["hello", "close"])


class TestDiscardRecording(unittest.TestCase):
    def test_discard_recording_drops_the_episode(self) -> None:
        script = reset_script(
            rec.record_started_message(1, episode_index=3),
            rec.record_discarded_message(2, episode_index=3),
        )
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            handle = robot.start_recording(rec.DATASET, rec.TASK)
            data = robot.discard_recording()
            self.assertFalse(handle.active)
        self.assertEqual(transport.sent_messages[3], {"type": "record_discard", "seq": 2})
        self.assertEqual(data, {"dataset": rec.DATASET, "format": rec.FORMAT, "episode_index": 3})

    def test_a_new_recording_can_start_after_a_discard(self) -> None:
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
            second = robot.recording(rec.DATASET, rec.TASK)
            second.stop()
        self.assertIsNot(first, second)
        self.assertFalse(first.active)
        self.assertFalse(second.active)
        self.assertEqual(second.episode_index, 1)
        types = [message["type"] for message in transport.sent_messages]
        self.assertEqual(types[2:6], ["record_start", "record_discard", "record_start", "record_stop"])


class TestRecordingContextManager(unittest.TestCase):
    def test_context_manager_commits_an_explicit_stop(self) -> None:
        script = reset_script(rec.record_started_message(1), rec.record_stopped_message(2, frames=4))
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            with robot.recording(rec.DATASET, rec.TASK) as episode:
                self.assertIsInstance(episode, threepio.RecordingHandle)
                self.assertTrue(episode.active)
                episode.stop(success=True)
            self.assertFalse(episode.active)
        types = [message["type"] for message in transport.sent_messages]
        self.assertNotIn("record_discard", types)
        self.assertEqual(types.count("record_stop"), 1)

    def test_context_manager_discards_on_clean_exit(self) -> None:
        script = reset_script(rec.record_started_message(1), rec.record_discarded_message(2))
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            with robot.recording(rec.DATASET, rec.TASK) as episode:
                pass
            self.assertFalse(episode.active)
        types = [message["type"] for message in transport.sent_messages]
        self.assertNotIn("record_stop", types)
        self.assertEqual(types.count("record_discard"), 1)

    def test_context_manager_discards_on_exception_and_keeps_it(self) -> None:
        script = reset_script(rec.record_started_message(1), rec.record_discarded_message(2))
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            with self.assertRaises(ValueError), robot.recording(rec.DATASET, rec.TASK) as episode:
                raise ValueError("boom")
            self.assertFalse(episode.active)
        self.assertIn("record_discard", [message["type"] for message in transport.sent_messages])

    def test_cleanup_error_does_not_mask_a_body_exception(self) -> None:
        script = reset_script(
            rec.record_started_message(1),
            rec.recording_error_message(2, "dataset_error", "busy"),
            *support.observation_script(3, tick=0),
        )
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            with self.assertRaises(ValueError), robot.recording(rec.DATASET, rec.TASK) as episode:
                raise ValueError("boom")
            self.assertTrue(episode.active)
            self.assertEqual(robot.reset()["neodroid/tick"], 0)
        self.assertIn("record_discard", [message["type"] for message in transport.sent_messages])

    def test_discard_error_propagates_on_a_clean_exit(self) -> None:
        script = reset_script(rec.record_started_message(1), rec.recording_error_message(2))
        transport = support.ScriptedTransport(script)
        with support.make_robot(transport) as robot:
            robot.reset()
            with self.assertRaises(threepio.RecordingError), robot.recording(rec.DATASET, rec.TASK):
                pass


class TestRecordingSpec(unittest.TestCase):
    def test_spec_includes_the_recording_block(self) -> None:
        block = {"active": True, "dataset": rec.DATASET, "format": rec.FORMAT}
        response = support.spec_response_message(0, recording=block)
        transport = support.ScriptedTransport([support.welcome_message(), response])
        with support.make_robot(transport) as robot:
            spec = robot.spec()
        self.assertEqual(spec["recording"], block)

    def test_spec_accepts_an_inactive_recording_block(self) -> None:
        block = {"active": False, "dataset": None, "format": None}
        response = support.spec_response_message(0, recording=block)
        transport = support.ScriptedTransport([support.welcome_message(), response])
        with support.make_robot(transport) as robot:
            spec = robot.spec()
        self.assertEqual(spec["recording"], block)

    def test_spec_rejects_a_malformed_recording_block(self) -> None:
        blocks = (
            {"active": "yes", "dataset": None, "format": None},
            {"active": False, "dataset": 3, "format": None},
            "recording",
        )
        for block in blocks:
            with self.subTest(block=block):
                response = support.spec_response_message(0, recording=block)
                transport = support.ScriptedTransport([support.welcome_message(), response])
                with support.make_robot(transport) as robot, self.assertRaises(threepio.ProtocolError):
                    robot.spec()


if __name__ == "__main__":
    unittest.main()
