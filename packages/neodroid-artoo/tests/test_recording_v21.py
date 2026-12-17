"""LeRobot v2.1 writer: tree layout, metadata, parquet values, stats, videos and append."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tests.recording_helpers import (
    CAMERA_KEYS,
    DATA_COLUMNS,
    FEATURE_KEYS,
    FPS,
    STRIPPED_KEYS,
    H,
    W,
    image,
    make_frame,
    open_writer,
    read_json,
    read_jsonl,
    read_video,
    record_episode,
    snapshot,
)

BASE_KEYS = {"min", "max", "mean", "std", "count"}
TASK_ZERO = "pick up the block"
TASK_ONE = "wipe the table"


def _expected_files() -> set[str]:
    files = {
        "meta/info.json",
        "meta/stats.json",
        "meta/tasks.jsonl",
        "meta/episodes.jsonl",
        "meta/episodes_stats.jsonl",
        "meta/neodroid/provenance.json",
        "meta/neodroid/episode_000000.json",
        "meta/neodroid/episode_000001.json",
    }
    for episode in (0, 1):
        files.add(f"data/chunk-000/episode_{episode:06d}.parquet")
        for key in STRIPPED_KEYS:
            files.add(f"videos/chunk-000/{key}/episode_{episode:06d}.mp4")
    return files


def _recorded_frames() -> list:
    return [make_frame(0, tick) for tick in range(5)] + [make_frame(1, tick) for tick in range(3)]


def _read_episodes(dataset: Path) -> list[dict]:
    return read_jsonl(dataset / "meta" / "episodes.jsonl")


class TestV21Layout(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "datasets"

    def _two_episodes(self) -> Path:
        writer = open_writer(self.root, "v2.1")
        record_episode(writer, task=TASK_ZERO, frames=5, success=True)
        record_episode(writer, task=TASK_ONE, frames=3, success=False)
        writer.close()
        return self.root / "demo"

    def _append_second_episode(self) -> Path:
        """Append one 2-frame episode named ``task two`` to the existing 1-episode dataset."""
        dataset = self.root / "demo"
        writer = open_writer(self.root, "v2.1")
        self.assertEqual(writer.begin_episode("task two"), 1)
        for tick in range(2):
            writer.add_frame(make_frame(1, tick))
        result = writer.finish_episode(False)
        self.assertEqual((result.episode_index, result.total_episodes, result.total_frames), (1, 2, 5))
        writer.close()
        return dataset

    def test_tree_has_exactly_the_v21_files(self) -> None:
        dataset = self._two_episodes()
        self.assertEqual(set(snapshot(dataset)), _expected_files())

    def test_info_json_has_v21_metadata(self) -> None:
        dataset = self._two_episodes()
        info = read_json(dataset / "meta" / "info.json")
        self.assertEqual((info["codebase_version"], info["robot_type"]), ("v2.1", "panda"))
        self.assertEqual(
            (info["total_episodes"], info["total_frames"], info["total_tasks"], info["total_videos"]),
            (2, 8, 2, 4),
        )
        self.assertEqual((info["total_chunks"], info["chunks_size"], info["fps"]), (1, 1000, 15))
        self.assertEqual(info["splits"], {"train": "0:2"})
        self.assertEqual(info["data_path"], "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
        self.assertEqual(
            info["video_path"], "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        )
        self.assertEqual(list(info["features"]), FEATURE_KEYS)
        exterior = info["features"]["exterior_image_1_left"]
        self.assertEqual((exterior["dtype"], exterior["shape"]), ("video", [H, W, 3]))
        self.assertEqual((exterior["info"]["video.codec"], exterior["info"]["video.pix_fmt"]), ("h264", "yuv420p"))
        self.assertEqual(info["features"]["actions"]["shape"], [8])

    def test_episode_parquet_schema(self) -> None:
        dataset = self._two_episodes()
        schema = pq.read_schema(dataset / "data/chunk-000/episode_000000.parquet")
        self.assertEqual(schema.names, DATA_COLUMNS)
        for name in ("joint_position", "joint_velocity"):
            field_type = schema.field(name).type
            self.assertTrue(pa.types.is_fixed_size_list(field_type))
            self.assertEqual((field_type.list_size, field_type.value_type), (7, pa.float32()))
        self.assertEqual(schema.field("actions").type.list_size, 8)
        for name in ("gripper_position", "success", "timestamp"):
            self.assertEqual(schema.field(name).type, pa.float32())
        for name in ("frame_index", "episode_index", "index", "task_index"):
            self.assertEqual(schema.field(name).type, pa.int64())

    def test_episode_parquet_values(self) -> None:
        dataset = self._two_episodes()
        rows = pq.read_table(dataset / "data/chunk-000/episode_000000.parquet").to_pylist()
        for tick, row in enumerate(rows):
            np.testing.assert_allclose(row["joint_position"], [tick * 0.1] * 7, rtol=1e-6)
            np.testing.assert_allclose(row["actions"], (np.arange(8) + 1) * (tick + 1) / 10, rtol=1e-6)
            self.assertAlmostEqual(row["gripper_position"], 0.25, places=6)
            self.assertEqual((row["success"], row["frame_index"], row["episode_index"]), (1.0, tick, 0))
            self.assertEqual((row["index"], row["task_index"]), (tick, 0))
        second = pq.read_table(dataset / "data/chunk-000/episode_000001.parquet").to_pylist()
        self.assertEqual([row["index"] for row in second], [5, 6, 7])
        self.assertEqual([row["episode_index"] for row in second], [1, 1, 1])
        self.assertEqual([row["task_index"] for row in second], [1, 1, 1])
        self.assertEqual([row["success"] for row in second], [0.0, 0.0, 0.0])
        np.testing.assert_allclose([row["joint_position"][0] for row in second], [1.0, 1.1, 1.2], rtol=1e-6)

    def test_episode_jsonl_metadata_tasks_and_stats(self) -> None:
        dataset = self._two_episodes()
        self.assertEqual(
            _read_episodes(dataset),
            [
                {"episode_index": 0, "tasks": [TASK_ZERO], "length": 5},
                {"episode_index": 1, "tasks": [TASK_ONE], "length": 3},
            ],
        )
        self.assertEqual(
            read_jsonl(dataset / "meta" / "tasks.jsonl"),
            [{"task_index": 0, "task": TASK_ZERO}, {"task_index": 1, "task": TASK_ONE}],
        )
        episode_stats = read_jsonl(dataset / "meta" / "episodes_stats.jsonl")
        self.assertEqual([entry["episode_index"] for entry in episode_stats], [0, 1])
        first = episode_stats[0]["stats"]
        self.assertEqual(set(first), set(read_json(dataset / "meta" / "stats.json")))
        for feature, values in first.items():
            self.assertEqual(set(values), BASE_KEYS, feature)
        self.assertEqual(first["actions"]["count"], [5])
        self.assertEqual(np.asarray(first["actions"]["mean"]).shape, (8,))
        self.assertEqual(np.asarray(first["exterior_image_1_left"]["mean"]).shape, (3, 1, 1))
        self.assertEqual(np.asarray(first["success"]["mean"]).shape, (1,))
        self.assertEqual(episode_stats[1]["stats"]["actions"]["count"], [3])

    def test_global_stats_match_the_recorded_frames(self) -> None:
        dataset = self._two_episodes()
        stats = read_json(dataset / "meta" / "stats.json")
        frames = _recorded_frames()
        actions = np.stack([frame.action for frame in frames]).astype(np.float64)
        joint_positions = np.stack([frame.observation["joint_position"] for frame in frames]).astype(np.float64)
        np.testing.assert_allclose(stats["actions"]["mean"], actions.mean(axis=0), rtol=1e-9)
        np.testing.assert_allclose(stats["actions"]["std"], actions.std(axis=0), rtol=1e-9)
        np.testing.assert_allclose(stats["actions"]["min"], actions.min(axis=0), rtol=1e-9)
        np.testing.assert_allclose(stats["actions"]["max"], actions.max(axis=0), rtol=1e-9)
        np.testing.assert_allclose(stats["joint_position"]["mean"], joint_positions.mean(axis=0), rtol=1e-9)
        np.testing.assert_allclose(stats["success"]["mean"], [5.0 / 8.0], rtol=1e-9)
        np.testing.assert_allclose(stats["gripper_position"]["mean"], [(5 * 0.25 + 3 * 0.35) / 8], rtol=1e-6)
        for feature in stats:
            self.assertEqual(stats[feature]["count"], [8], feature)
        exterior = np.stack([frame.images[CAMERA_KEYS[0]] for frame in frames]).astype(np.float64) / 255.0
        mean = np.asarray(stats["exterior_image_1_left"]["mean"])
        self.assertEqual(mean.shape, (3, 1, 1))
        np.testing.assert_allclose(mean[:, 0, 0], exterior.reshape(-1, 3).mean(axis=0), rtol=1e-9)
        self.assertEqual(stats["exterior_image_1_left"]["count"], [8])

    def test_videos_are_h264_yuv420p_and_decode_approximately(self) -> None:
        dataset = self._two_episodes()
        for camera, key in enumerate(STRIPPED_KEYS):
            path = dataset / f"videos/chunk-000/{key}/episode_000000.mp4"
            frames, times, facts = read_video(path)
            self.assertEqual((facts["codec"], facts["pix_fmt"]), ("h264", "yuv420p"))
            self.assertEqual((facts["width"], facts["height"]), (W, H))
            self.assertEqual(times, [tick / FPS for tick in range(5)])
            for tick, decoded in enumerate(frames):
                expected = image(0, tick, camera).reshape(-1, 3).mean(axis=0) / 255.0
                observed = decoded.reshape(-1, 3).mean(axis=0) / 255.0
                np.testing.assert_allclose(observed, expected, atol=0.03)

    def test_append_across_sessions_updates_metadata(self) -> None:
        writer = open_writer(self.root, "v2.1")
        record_episode(writer, task="task one", frames=3, success=True)
        writer.close()
        dataset = self._append_second_episode()
        info = read_json(dataset / "meta" / "info.json")
        self.assertEqual((info["total_episodes"], info["total_frames"], info["total_tasks"]), (2, 5, 2))
        self.assertEqual((info["total_videos"], info["splits"]), (4, {"train": "0:2"}))
        self.assertEqual(
            read_jsonl(dataset / "meta" / "tasks.jsonl"),
            [{"task_index": 0, "task": "task one"}, {"task_index": 1, "task": "task two"}],
        )
        self.assertEqual([entry["length"] for entry in _read_episodes(dataset)], [3, 2])
        self.assertEqual(read_json(dataset / "meta" / "stats.json")["actions"]["count"], [5])
        table = pq.read_table(dataset / "data/chunk-000/episode_000001.parquet")
        self.assertEqual(table.column("index").to_pylist(), [3, 4])
        self.assertEqual(table.column("task_index").to_pylist(), [1, 1])

    def test_append_keeps_old_shards_and_existing_task_indices(self) -> None:
        writer = open_writer(self.root, "v2.1")
        record_episode(writer, task="task one", frames=3, success=True)
        writer.close()
        dataset = self.root / "demo"
        old = snapshot(dataset)
        self._append_second_episode()
        after = snapshot(dataset)
        for unchanged in (
            "data/chunk-000/episode_000000.parquet",
            "videos/chunk-000/exterior_image_1_left/episode_000000.mp4",
            "videos/chunk-000/wrist_image_left/episode_000000.mp4",
        ):
            self.assertEqual(after[unchanged], old[unchanged])
        writer = open_writer(self.root, "v2.1")
        self.assertEqual(writer.begin_episode("task two"), 2)
        writer.add_frame(make_frame(2, 0))
        writer.finish_episode(True)
        writer.close()
        third = pq.read_table(dataset / "data/chunk-000/episode_000002.parquet")
        self.assertEqual(third.column("task_index").to_pylist(), [1])
        self.assertEqual(len(read_jsonl(dataset / "meta" / "tasks.jsonl")), 2)
        self.assertEqual(len(_read_episodes(dataset)), 3)

    def test_a_discarded_task_is_not_persisted_and_the_index_is_reused(self) -> None:
        writer = open_writer(self.root, "v2.1")
        record_episode(writer, task="kept", frames=2, success=True)
        self.assertEqual(writer.begin_episode("ghost"), 1)
        writer.add_frame(make_frame(1, 0))
        writer.discard_episode()
        self.assertEqual(writer.begin_episode("next"), 1)
        writer.add_frame(make_frame(1, 0))
        writer.finish_episode(True)
        writer.close()
        dataset = self.root / "demo"
        self.assertEqual([item["task"] for item in read_jsonl(dataset / "meta" / "tasks.jsonl")], ["kept", "next"])
        table = pq.read_table(dataset / "data/chunk-000/episode_000001.parquet")
        self.assertEqual(table.column("task_index").to_pylist(), [1])


if __name__ == "__main__":
    unittest.main()
