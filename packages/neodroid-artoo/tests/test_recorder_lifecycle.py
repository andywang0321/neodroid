"""Recorder stop, discard and abort transitions, and the free-space helper."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from artoo.recording.values import free_gb

from tests.recorder_case import RecorderCase


class TestStopDiscardAbort(RecorderCase):
    def test_stop_commits_success_and_returns_the_record_stopped_data(self) -> None:
        self.start()
        self.add_frame(tick=0)
        self.add_frame(tick=1)
        data = self.recorder.stop(True)
        self.assertEqual(
            data,
            {
                "dataset": "demo",
                "format": "v3.0",
                "episode_index": 0,
                "outcome": "success",
                "success": 1.0,
                "frames": 2,
            },
        )
        episode = self.writers.last.episodes[0]
        self.assertTrue(episode.success)
        self.assertEqual([frame.tick for frame in episode.frames], [0, 1])
        self.assertTrue(self.writers.last.closed)
        self.assertFalse(self.recorder.active)
        self.assertEqual(self.recorder.spec(), {"active": False, "dataset": None, "format": None})

    def test_stop_failure_commits_success_zero(self) -> None:
        self.start()
        self.add_frame()
        data = self.recorder.stop(False)
        self.assertEqual((data["outcome"], data["success"]), ("failure", 0.0))
        self.assertFalse(self.writers.last.episodes[0].success)

    def test_stop_with_zero_frames_reports_zero(self) -> None:
        self.start()
        data = self.recorder.stop(True)
        self.assertEqual((data["frames"], data["episode_index"]), (0, 0))
        self.assertEqual(self.writers.last.episodes[0].frames, [])

    def test_discard_drops_the_in_progress_episode(self) -> None:
        self.start()
        self.add_frame()
        data = self.recorder.discard()
        self.assertEqual(data, {"dataset": "demo", "format": "v3.0", "episode_index": 0})
        self.assertEqual(self.writers.last.discarded, [0])
        self.assertEqual(self.writers.last.episodes, [])
        self.assertTrue(self.writers.last.closed)
        self.assertFalse(self.recorder.active)

    def test_abort_finalises_the_episode_as_aborted_once(self) -> None:
        self.start()
        self.add_frame()
        self.recorder.abort()
        episode = self.writers.last.episodes[0]
        self.assertFalse(episode.success)
        self.assertEqual(len(episode.frames), 1)
        self.assertTrue(self.writers.last.closed)
        self.assertFalse(self.recorder.active)
        self.recorder.abort()
        self.assertEqual(len(self.writers.last.episodes), 1)

    def test_abort_without_an_episode_is_a_no_op(self) -> None:
        self.recorder.abort()
        self.assertEqual(self.writers.writers, [])

    def test_abort_swallows_writer_failures(self) -> None:
        self.start()
        self.add_frame()
        writer = self.writers.last
        writer.finish_error = RuntimeError("finish failed")
        writer.discard_error = RuntimeError("discard failed")
        writer.close_error = RuntimeError("close failed")
        self.recorder.abort()
        self.assertFalse(self.recorder.active)

    def test_finish_failure_is_a_dataset_error_and_deactivates(self) -> None:
        self.start()
        self.add_frame()
        self.writers.last.finish_error = RuntimeError("metadata write failed")
        error = self.assert_code("dataset_error", lambda: self.recorder.stop(True))
        self.assertIn("metadata write failed", error.message)
        self.assertFalse(self.recorder.active)
        self.assertTrue(self.writers.last.closed)

    def test_start_after_stop_opens_a_fresh_writer(self) -> None:
        self.start()
        self.add_frame()
        self.recorder.stop(True)
        data = self.start("second", "sort", "v2.1")
        self.assertEqual(data["dataset"], "second")
        self.assertEqual(len(self.writers.calls), 2)
        self.assertEqual((self.writers.calls[1]["name"], self.writers.calls[1]["format"]), ("second", "v2.1"))
        self.assertTrue(self.recorder.active)


class TestFreeGb(unittest.TestCase):
    def test_missing_path_uses_the_nearest_existing_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertGreaterEqual(free_gb(Path(tmp) / "a" / "b"), 0.0)


if __name__ == "__main__":
    unittest.main()
