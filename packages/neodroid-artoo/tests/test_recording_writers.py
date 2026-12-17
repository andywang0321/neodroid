"""Factory and DatasetWriter contract tests shared by both LeRobot format writers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from artoo.recording.frames import EpisodeFrame
from artoo.recording.writers import (
    DatasetWriter,
    FormatMismatchError,
    UnknownFormatError,
    WriterError,
)

from tests.recording_helpers import (
    CAMERA_KEYS,
    CAMERA_SHAPES,
    STRIPPED_KEYS,
    H,
    W,
    make_frame,
    open_writer,
    read_json,
    record_episode,
    snapshot,
)

FORMATS = ("v2.1", "v3.0")


class TestOpenDataset(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "datasets"

    def test_creates_an_empty_dataset_tree(self) -> None:
        for fmt in FORMATS:
            with self.subTest(fmt=fmt):
                writer = open_writer(self.root / fmt, fmt)
                self.assertIsInstance(writer, DatasetWriter)
                self.assertEqual((writer.format, writer.name), (fmt, "demo"))
                dataset = self.root / fmt / "demo"
                info = read_json(dataset / "meta" / "info.json")
                self.assertEqual(info["codebase_version"], fmt)
                self.assertEqual(info["fps"], 15)
                self.assertEqual(info["total_episodes"], 0)
                self.assertEqual(info["total_frames"], 0)
                self.assertEqual(info["splits"], {})
                self.assertTrue((dataset / "meta" / "neodroid" / "provenance.json").is_file())
                self.assertEqual(sorted(path.name for path in (dataset / "meta").iterdir()), ["info.json", "neodroid"])
                writer.close()

    def test_validates_format_name_and_cameras(self) -> None:
        with self.assertRaises(UnknownFormatError):
            open_writer(self.root, "v2.0")
        for bad_name in ("../escape", "a/b", "", ".hidden", "bad name"):
            with self.subTest(name=bad_name), self.assertRaises(WriterError):
                open_writer(self.root, "v2.1", name=bad_name)
        with self.assertRaises(WriterError):
            open_writer(self.root, "v2.1", camera_keys=("observation/unknown",))
        with self.assertRaises(WriterError):
            open_writer(self.root, "v2.1", camera_shapes={CAMERA_KEYS[0]: (H, W)})
        with self.assertRaises(WriterError):
            open_writer(self.root, "v2.1", camera_shapes={CAMERA_KEYS[0]: (H, W + 1), CAMERA_KEYS[1]: (H, W)})
        with self.assertRaises(WriterError):
            open_writer(self.root, "v2.1", fps=0.0)
        self.assertFalse((self.root / "v2.1").exists())

    def test_existing_non_dataset_directory_is_rejected(self) -> None:
        junk = self.root / "junk"
        junk.mkdir(parents=True)
        (junk / "whatever.txt").write_text("not a dataset")
        with self.assertRaises(WriterError):
            open_writer(self.root, "v3.0", name="junk")
        (self.root / "empty").mkdir()
        writer = open_writer(self.root, "v3.0", name="empty")
        self.assertEqual(writer.begin_episode("task one"), 0)
        writer.discard_episode()
        writer.close()
        self.assertTrue((self.root / "empty" / "meta" / "info.json").is_file())

    def test_reopening_with_another_format_is_a_mismatch(self) -> None:
        for created, requested in (("v2.1", "v3.0"), ("v3.0", "v2.1")):
            with self.subTest(created=created, requested=requested):
                root = self.root / created
                writer = open_writer(root, created)
                record_episode(writer, task="task one", frames=2, success=True)
                writer.close()
                with self.assertRaises(FormatMismatchError) as caught:
                    open_writer(root, requested)
                self.assertIn(f"is {created}", str(caught.exception))
                self.assertIn(f"requested {requested}", str(caught.exception))
                self.assertIsInstance(caught.exception, WriterError)

    def test_reopening_with_other_cameras_or_fps_is_rejected(self) -> None:
        writer = open_writer(self.root, "v3.0")
        record_episode(writer, task="task one", frames=2, success=True)
        writer.close()
        with self.assertRaises(WriterError):
            open_writer(self.root, "v3.0", camera_shapes={CAMERA_KEYS[0]: (H, W + 2), CAMERA_KEYS[1]: (H, W)})
        with self.assertRaises(WriterError):
            open_writer(self.root, "v3.0", fps=30.0)
        with self.assertRaises(WriterError):
            open_writer(self.root, "v3.0", camera_keys=(CAMERA_KEYS[0],), camera_shapes={CAMERA_KEYS[0]: (H, W)})
        reversed_keys = CAMERA_KEYS[::-1]
        with self.assertRaises(WriterError):
            open_writer(self.root, "v3.0", camera_keys=reversed_keys, camera_shapes=CAMERA_SHAPES)
        reopened = open_writer(self.root, "v3.0")
        self.assertEqual(reopened.begin_episode("task two"), 1)
        reopened.discard_episode()
        reopened.close()

    def test_camera_keys_and_shapes_may_be_stripped_or_prefixed(self) -> None:
        writer = open_writer(
            self.root, "v3.0", camera_keys=STRIPPED_KEYS, camera_shapes={key: (H, W) for key in STRIPPED_KEYS}
        )
        frame = make_frame(0, 0)
        stripped = EpisodeFrame(
            observation={key.replace("observation/", ""): value for key, value in frame.observation.items()},
            action=frame.action,
            images={key.replace("observation/", ""): value for key, value in frame.images.items()},
            tick=frame.tick,
            t_capture_ns=frame.t_capture_ns,
            t_apply_ns=frame.t_apply_ns,
            action_mode=frame.action_mode,
            raw_action=frame.raw_action,
        )
        writer.begin_episode("stripped keys")
        writer.add_frame(stripped)
        self.assertEqual(writer.finish_episode(True).frames, 1)
        writer.close()
        info = read_json(self.root / "demo" / "meta" / "info.json")
        self.assertEqual(list(info["features"])[: len(STRIPPED_KEYS)], list(STRIPPED_KEYS))
        self.assertFalse(any("/" in key for key in info["features"]))


class TestEpisodeLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "datasets"

    def test_begin_add_finish_and_zero_frame_episodes(self) -> None:
        writer = open_writer(self.root, "v2.1")
        self.assertEqual(writer.begin_episode("the task"), 0)
        with self.assertRaises(WriterError):
            writer.begin_episode("again")
        writer.add_frame(make_frame(0, 0))
        result = writer.finish_episode(True)
        self.assertEqual(
            (result.episode_index, result.frames, result.success, result.total_episodes, result.total_frames),
            (0, 1, 1.0, 1, 1),
        )
        self.assertEqual(writer.begin_episode("second"), 1)
        empty = writer.finish_episode(False)
        self.assertEqual(
            (empty.episode_index, empty.frames, empty.success, empty.total_episodes, empty.total_frames),
            (1, 0, 0.0, 1, 1),
        )
        self.assertEqual(writer.begin_episode("third"), 1)
        writer.discard_episode()
        writer.close()

    def test_misuse_raises_without_corrupting_the_episode(self) -> None:
        writer = open_writer(self.root, "v2.1")
        with self.assertRaises(WriterError):
            writer.add_frame(make_frame(0, 0))
        with self.assertRaises(WriterError):
            writer.finish_episode(True)
        with self.assertRaises(WriterError):
            writer.begin_episode("   ")
        writer.begin_episode("task")
        broken = make_frame(0, 0)
        broken = EpisodeFrame(**{**broken.__dict__, "action": np.zeros(3, dtype=np.float32)})
        with self.assertRaises(WriterError):
            writer.add_frame(broken)
        with self.assertRaises(WriterError):
            writer.finish_episode(1)  # type: ignore[arg-type]
        writer.add_frame(make_frame(0, 0))
        self.assertEqual(writer.finish_episode(True).frames, 1)
        writer.close()

    def test_closed_writer_rejects_work_but_close_and_discard_are_idempotent(self) -> None:
        writer = open_writer(self.root, "v3.0")
        writer.close()
        writer.close()
        writer.discard_episode()
        with self.assertRaises(WriterError):
            writer.begin_episode("task")
        with self.assertRaises(WriterError):
            writer.add_frame(make_frame(0, 0))
        with self.assertRaises(WriterError):
            writer.finish_episode(True)

    def test_discard_leaves_an_existing_dataset_byte_identical(self) -> None:
        for fmt in FORMATS:
            with self.subTest(fmt=fmt):
                root = self.root / fmt
                writer = open_writer(root, fmt)
                record_episode(writer, task="kept", frames=3, success=True)
                writer.close()
                before = snapshot(root / "demo")
                writer = open_writer(root, fmt)
                self.assertEqual(writer.begin_episode("discarded task"), 1)
                for tick in range(4):
                    writer.add_frame(make_frame(1, tick))
                writer.discard_episode()
                writer.close()
                self.assertEqual(snapshot(root / "demo"), before)

    def test_discard_on_a_fresh_dataset_leaves_no_episode_artifacts(self) -> None:
        writer = open_writer(self.root, "v3.0")
        writer.begin_episode("never finished")
        writer.add_frame(make_frame(0, 0))
        writer.discard_episode()
        writer.close()
        dataset = self.root / "demo"
        info = read_json(dataset / "meta" / "info.json")
        self.assertEqual((info["total_episodes"], info["total_frames"]), (0, 0))
        self.assertFalse((dataset / "data").exists())
        self.assertFalse((dataset / "meta" / "tasks.parquet").exists())
        self.assertEqual(list((dataset / "meta").glob("episode*")), [])
        self.assertEqual(list((dataset / "meta" / "neodroid").glob("episode_*")), [])


class TestSidecar(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "datasets"

    def test_provenance_and_per_frame_diagnostics_are_written(self) -> None:
        writer = open_writer(self.root, "v3.0")
        record_episode(writer, task="sidecar task", frames=3, success=True, warnings=("ik_failure",))
        writer.close()
        dataset = self.root / "demo"
        provenance = read_json(dataset / "meta" / "neodroid" / "provenance.json")
        self.assertEqual(provenance["dataset"], "demo")
        self.assertEqual(provenance["format"], "v3.0")
        self.assertEqual(provenance["fps"], 15.0)
        self.assertEqual(provenance["camera_keys"], list(STRIPPED_KEYS))
        self.assertEqual(provenance["camera_shapes"], {key: [H, W] for key in STRIPPED_KEYS})
        self.assertEqual(provenance["provenance"]["station"], "fake")
        self.assertIn("created_at", provenance)
        episode = read_json(dataset / "meta" / "neodroid" / "episode_000000.json")
        self.assertEqual(episode["episode_index"], 0)
        self.assertEqual(episode["task"], "sidecar task")
        self.assertEqual(episode["success"], 1.0)
        self.assertEqual(episode["frames"], 3)
        self.assertEqual(episode["provenance"]["config_hash"], "abc123")
        self.assertEqual(len(episode["diagnostics"]), 3)
        first = episode["diagnostics"][0]
        self.assertEqual(first["tick"], 0)
        self.assertEqual(first["t_capture_ns"], 1_000_000)
        self.assertEqual(first["t_apply_ns"], 6_000_000)
        self.assertEqual(first["dt_ns"], 5_000_000)
        self.assertEqual(first["action_mode"], "joint_velocity")
        self.assertEqual(first["raw_action"], [float(i) for i in range(8)])
        self.assertEqual(first["warnings"], ["ik_failure"])
        np.testing.assert_allclose(first["joint_target"], [0.2] * 7, rtol=1e-6)
        self.assertEqual(episode["diagnostics"][1]["warnings"], [])

    def test_episode_sidecar_files_use_six_digit_indices(self) -> None:
        writer = open_writer(self.root, "v2.1")
        record_episode(writer, task="task one", frames=1, success=False)
        record_episode(writer, task="task two", frames=1, success=True)
        writer.close()
        sidecar = self.root / "demo" / "meta" / "neodroid"
        self.assertEqual(
            sorted(path.name for path in sidecar.glob("episode_*.json")), ["episode_000000.json", "episode_000001.json"]
        )
        second = read_json(sidecar / "episode_000001.json")
        self.assertEqual(second["episode_index"], 1)
        self.assertEqual(second["success"], 1.0)
        self.assertEqual(second["task"], "task two")


if __name__ == "__main__":
    unittest.main()
