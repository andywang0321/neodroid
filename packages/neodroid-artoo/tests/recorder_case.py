"""Shared base case for the Recorder unit tests: temp root, fake writer, patched free space."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

from artoo.recording.recorder import Recorder
from artoo.recording.values import RecordingError

from tests.recording_doubles import (
    FakeWriters,
    disk_usage_gb,
    fake_frame,
    pending_observation,
    recorder_config,
)

JOINT_ACTION = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4]
EMPTY_SPACE = "artoo.recording.values.shutil.disk_usage"


class RecorderCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "datasets"
        self.config = recorder_config(self.root)
        self.writers = FakeWriters()
        self.recorder = self.make_recorder()
        patcher = patch(EMPTY_SPACE, return_value=disk_usage_gb(100.0))
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_recorder(self, **dataset_overrides: object) -> Recorder:
        if dataset_overrides:
            return Recorder(recorder_config(self.root, **dataset_overrides), self.writers, fake_frame)
        return Recorder(self.config, self.writers, fake_frame)

    def start(self, dataset: str = "demo", task: str = "pick up the block", fmt: str = "v3.0") -> dict:
        return self.recorder.start(dataset, task, fmt)

    def add_frame(self, tick: int = 0, gripper: float = 0.25) -> None:
        self.recorder.pending(pending_observation(tick=tick, gripper=gripper))
        self.recorder.step(JOINT_ACTION, "joint_velocity", tuple(JOINT_ACTION), 1000 + tick, ())

    def assert_code(self, code: str, call: Callable[[], object]) -> RecordingError:
        with self.assertRaises(RecordingError) as caught:
            call()
        self.assertEqual(caught.exception.code, code)
        return caught.exception
