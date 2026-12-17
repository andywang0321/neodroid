"""The Recorder state machine with a fake writer: start, steps and guards."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
from artoo.recording.recorder import Recorder

from tests.recorder_case import EMPTY_SPACE, JOINT_ACTION, RecorderCase
from tests.recording_doubles import (
    CAMERA_KEYS,
    RECORD_SHAPE,
    FakeWriter,
    disk_usage_gb,
    fake_frame,
    pending_observation,
)


class TestStart(RecorderCase):
    def test_start_opens_the_writer_with_the_recorder_settings(self) -> None:
        data = self.start()
        self.assertEqual(data, {"dataset": "demo", "format": "v3.0", "task": "pick up the block", "episode_index": 0})
        self.assertEqual(len(self.writers.calls), 1)
        call = self.writers.calls[0]
        self.assertEqual(call["root"], self.root)
        self.assertEqual((call["name"], call["format"], call["fps"]), ("demo", "v3.0", 100.0))
        self.assertEqual(call["camera_keys"], CAMERA_KEYS)
        self.assertEqual(call["camera_shapes"], {key: RECORD_SHAPE[:2] for key in CAMERA_KEYS})
        self.assertEqual(call["provenance"], {"station": "test"})
        self.assertEqual(self.writers.last.active_task, "pick up the block")
        self.assertEqual(self.recorder.spec(), {"active": True, "dataset": "demo", "format": "v3.0"})

    def test_start_rejects_bad_fields_before_opening_a_writer(self) -> None:
        cases = (
            ("../escape", "task", "v3.0", "invalid_request"),
            ("bad name", "task", "v3.0", "invalid_request"),
            ("demo", " ", "v3.0", "invalid_request"),
            ("demo", "task", "v1.0", "invalid_format"),
            ("demo", "task", "", "invalid_format"),
        )
        for dataset, task, fmt, code in cases:
            with self.subTest(dataset=dataset, task=task, fmt=fmt):
                error = self.assert_code(
                    code, lambda dataset=dataset, task=task, fmt=fmt: self.start(dataset, task, fmt)
                )
                self.assertTrue(error.message)
        self.assertEqual(self.writers.calls, [])
        self.assertFalse(self.recorder.active)

    def test_start_twice_is_already_recording(self) -> None:
        self.start()
        self.assert_code("already_recording", lambda: self.start("other"))
        self.assertEqual(len(self.writers.writers), 1)

    def test_reopening_with_another_format_is_format_mismatch(self) -> None:
        meta = self.root / "demo" / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text('{"codebase_version": "v2.1"}', encoding="utf-8")
        self.assert_code("format_mismatch", lambda: self.start(fmt="v3.0"))
        self.assertEqual(self.writers.calls, [])
        self.assertEqual(self.start(fmt="v2.1")["format"], "v2.1")

    def test_start_below_min_free_gb_is_insufficient_space(self) -> None:
        self.recorder = self.make_recorder(min_free_gb=10.0, abort_free_gb=2.0)
        with patch(EMPTY_SPACE, return_value=disk_usage_gb(3.0)):
            error = self.assert_code("insufficient_space", lambda: self.start())
        self.assertIn("GiB", error.message)
        self.assertEqual(self.writers.calls, [])
        self.assertFalse(self.recorder.active)

    def test_writer_open_failure_is_dataset_error(self) -> None:
        self.writers.fail_with = OSError("no permission")
        error = self.assert_code("dataset_error", lambda: self.start())
        self.assertIn("no permission", error.message)
        self.assertFalse(self.recorder.active)

    def test_begin_episode_failure_is_dataset_error_and_closes_the_writer(self) -> None:
        writer = FakeWriter()
        writer.begin_error = RuntimeError("bad metadata")
        self.recorder = Recorder(self.config, lambda *args, **kwargs: writer, fake_frame)
        self.assert_code("dataset_error", lambda: self.start())
        self.assertTrue(writer.closed)
        self.assertFalse(self.recorder.active)


class TestSteps(RecorderCase):
    def test_step_pairs_the_pending_observation_with_the_action(self) -> None:
        self.start()
        self.recorder.pending(pending_observation(tick=3, gripper=0.4, t_capture_ns=777))
        action = (0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4)
        self.recorder.step(action, "joint_velocity", action, 555, ("late_action",))
        self.assertEqual(self.writers.last.episodes, [])
        data = self.recorder.stop(True)
        self.assertEqual(data["frames"], 1)
        frame = self.writers.last.episodes[0].frames[0]
        self.assertEqual((frame.tick, frame.t_capture_ns, frame.t_apply_ns), (3, 777, 555))
        self.assertEqual(
            (frame.action_mode, frame.raw_action, frame.warnings), ("joint_velocity", action, ("late_action",))
        )
        self.assertEqual((frame.action.dtype, frame.action.shape), (np.float32, (8,)))
        self.assertEqual(
            set(frame.observation), {"joint_position", "joint_velocity", "gripper_position", "joint_target"}
        )
        self.assertEqual(frame.observation["joint_position"].dtype, np.float32)
        np.testing.assert_allclose(frame.observation["joint_position"], [0.3 + index for index in range(7)])
        np.testing.assert_allclose(frame.observation["gripper_position"], [0.4])
        self.assertEqual(set(frame.images), set(CAMERA_KEYS))
        self.assertEqual(frame.images[CAMERA_KEYS[0]].shape, RECORD_SHAPE)
        self.assertEqual(int(frame.images[CAMERA_KEYS[0]][0, 0, 0]), 43)

    def test_step_without_a_pending_observation_aborts(self) -> None:
        self.start()
        error = self.assert_code(
            "not_recording",
            lambda: self.recorder.step(JOINT_ACTION, "joint_velocity", tuple(JOINT_ACTION), 1, ()),
        )
        self.assertIn("pending", error.message)
        self.assertFalse(self.recorder.active)
        self.assertFalse(self.writers.last.episodes[0].success)

    def test_writer_add_failure_aborts_the_episode_as_zero(self) -> None:
        self.start()
        self.writers.last.add_error = RuntimeError("bad frame")
        self.recorder.pending(pending_observation())
        error = self.assert_code(
            "dataset_error",
            lambda: self.recorder.step(JOINT_ACTION, "joint_velocity", tuple(JOINT_ACTION), 1, ()),
        )
        self.assertIn("bad frame", error.message)
        self.assertFalse(self.recorder.active)
        self.assertFalse(self.writers.last.episodes[0].success)
        self.assertEqual(self.writers.last.episodes[0].frames, [])
        self.assertTrue(self.writers.last.closed)

    def test_low_space_during_the_episode_aborts_it(self) -> None:
        self.recorder = self.make_recorder(min_free_gb=10.0, abort_free_gb=2.0)
        self.start()
        self.add_frame()
        with patch(EMPTY_SPACE, return_value=disk_usage_gb(1.0)):
            self.recorder.pending(pending_observation(tick=1))
            error = self.assert_code(
                "insufficient_space",
                lambda: self.recorder.step(JOINT_ACTION, "joint_velocity", tuple(JOINT_ACTION), 2, ()),
            )
        self.assertIn("abort_free_gb", error.message)
        episode = self.writers.last.episodes[0]
        self.assertFalse(episode.success)
        self.assertEqual(len(episode.frames), 1)
        self.assertFalse(self.recorder.active)

    def test_hold_records_the_zero_joint_action_with_the_measured_gripper(self) -> None:
        self.start()
        self.recorder.pending(pending_observation(tick=1, gripper=0.4))
        self.recorder.step(None, "joint_velocity", None, 123, ())
        self.recorder.stop(True)
        frame = self.writers.last.episodes[0].frames[0]
        expected = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4]
        np.testing.assert_allclose(frame.action, expected)
        self.assertEqual(frame.raw_action, tuple(expected))
        self.assertEqual(frame.action_mode, "joint_velocity")

    def test_hold_with_an_incoming_cartesian_mode_is_recorded_as_a_joint_hold(self) -> None:
        self.start()
        self.recorder.pending(pending_observation(gripper=0.3))
        self.recorder.step(None, "cartesian_velocity", None, 123, ())
        self.recorder.stop(True)
        frame = self.writers.last.episodes[0].frames[0]
        self.assertEqual(frame.action_mode, "joint_velocity")
        np.testing.assert_allclose(frame.action, [0.0] * 7 + [0.3])

    def test_stop_and_discard_need_an_active_episode(self) -> None:
        self.assert_code("not_recording", lambda: self.recorder.stop(True))
        self.assert_code("not_recording", lambda: self.recorder.discard())
        self.start()
        self.add_frame()
        self.recorder.stop(True)
        self.assert_code("not_recording", lambda: self.recorder.stop(True))
        self.assert_code("not_recording", lambda: self.recorder.discard())
