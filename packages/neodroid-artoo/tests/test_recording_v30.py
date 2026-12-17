"""LeRobot v3.0 writer: one-episode shards, metadata columns, stats, videos and append."""

from __future__ import annotations

import json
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
    V30_INFO_KEYS,
    H,
    W,
    image,
    make_frame,
    open_writer,
    read_json,
    read_video,
    record_episode,
    snapshot,
)

TASK_ZERO = "pick up the block"
TASK_ONE = "wipe the table"
QUANTILE_KEYS = {"q01", "q10", "q50", "q90", "q99"}


def _expected_files() -> set[str]:
    files = {
        "meta/info.json",
        "meta/stats.json",
        "meta/tasks.parquet",
        "meta/neodroid/provenance.json",
        "meta/neodroid/episode_000000.json",
        "meta/neodroid/episode_000001.json",
    }
    for episode in (0, 1):
        files.add(f"meta/episodes/chunk-000/file-{episode:03d}.parquet")
        files.add(f"data/chunk-000/file-{episode:03d}.parquet")
        for key in STRIPPED_KEYS:
            files.add(f"videos/{key}/chunk-000/file-{episode:03d}.mp4")
    return files


def _recorded_frames() -> list:
    return [make_frame(0, tick) for tick in range(5)] + [make_frame(1, tick) for tick in range(3)]


def _schema_signature(path: Path) -> list[tuple[str, str]]:
    schema = pq.read_schema(path)
    return [(field.name, str(field.type)) for field in schema]


class TestV30Layout(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "datasets"

    def _two_episodes(self) -> Path:
        writer = open_writer(self.root, "v3.0")
        record_episode(writer, task=TASK_ZERO, frames=5, success=True)
        record_episode(writer, task=TASK_ONE, frames=3, success=False)
        writer.close()
        return self.root / "demo"

    def _append_second_episode(self) -> Path:
        """Append one 2-frame episode named ``task two`` to the existing 1-episode dataset."""
        dataset = self.root / "demo"
        writer = open_writer(self.root, "v3.0")
        self.assertEqual(writer.begin_episode("task two"), 1)
        for tick in range(2):
            writer.add_frame(make_frame(1, tick))
        result = writer.finish_episode(False)
        self.assertEqual((result.episode_index, result.total_episodes, result.total_frames), (1, 2, 5))
        writer.close()
        return dataset

    def test_tree_has_exactly_the_v30_shards(self) -> None:
        dataset = self._two_episodes()
        self.assertEqual(set(snapshot(dataset)), _expected_files())

    def test_info_json_has_v30_metadata(self) -> None:
        dataset = self._two_episodes()
        info = read_json(dataset / "meta" / "info.json")
        self.assertEqual(set(info), V30_INFO_KEYS)
        self.assertEqual((info["codebase_version"], info["robot_type"], info["fps"]), ("v3.0", "panda", 15))
        self.assertEqual(
            (info["total_episodes"], info["total_frames"], info["total_tasks"], info["splits"]),
            (2, 8, 2, {"train": "0:2"}),
        )
        self.assertEqual(info["chunks_size"], 1000)
        self.assertEqual((info["data_files_size_in_mb"], info["video_files_size_in_mb"]), (100, 200))
        self.assertEqual(info["data_path"], "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
        self.assertEqual(info["video_path"], "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
        self.assertEqual(list(info["features"]), FEATURE_KEYS)
        self.assertEqual(info["features"]["exterior_image_1_left"]["info"]["video.codec"], "h264")
        self.assertEqual(info["features"]["wrist_image_left"]["shape"], [H, W, 3])
        self.assertEqual(info["features"]["actions"]["shape"], [8])

    def test_tasks_parquet_is_readable_as_a_task_index(self) -> None:
        dataset = self._two_episodes()
        table = pq.read_table(dataset / "meta" / "tasks.parquet")
        self.assertEqual(table.column("task_index").to_pylist(), [0, 1])
        self.assertEqual(table.column("task").to_pylist(), [TASK_ZERO, TASK_ONE])
        self.assertTrue(pa.types.is_integer(table.schema.field("task_index").type))
        metadata = json.loads(table.schema.metadata[b"pandas"])
        self.assertEqual(metadata["index_columns"], ["task"])
        self.assertEqual([column["name"] for column in metadata["columns"]], ["task_index", "task"])

    def test_data_parquet_columns(self) -> None:
        dataset = self._two_episodes()
        schema = pq.read_schema(dataset / "data/chunk-000/file-000.parquet")
        self.assertEqual(schema.names, DATA_COLUMNS)
        self.assertEqual(schema.field("actions").type.list_size, 8)
        self.assertEqual(schema.field("joint_position").type.list_size, 7)
        self.assertTrue(pa.types.is_float32(schema.field("actions").type.value_type))
        self.assertEqual(schema.field("timestamp").type, pa.float32())
        for name in ("frame_index", "episode_index", "index", "task_index"):
            self.assertEqual(schema.field(name).type, pa.int64())

    def test_data_parquet_values_use_global_indices(self) -> None:
        dataset = self._two_episodes()
        rows = pq.read_table(dataset / "data/chunk-000/file-000.parquet").to_pylist()
        self.assertEqual([row["index"] for row in rows], [0, 1, 2, 3, 4])
        self.assertEqual([row["frame_index"] for row in rows], [0, 1, 2, 3, 4])
        self.assertEqual([row["episode_index"] for row in rows], [0, 0, 0, 0, 0])
        self.assertEqual([row["task_index"] for row in rows], [0, 0, 0, 0, 0])
        self.assertEqual([row["success"] for row in rows], [1.0] * 5)
        np.testing.assert_allclose([row["timestamp"] for row in rows], np.arange(5) / FPS, rtol=1e-6)
        second = pq.read_table(dataset / "data/chunk-000/file-001.parquet").to_pylist()
        self.assertEqual([row["index"] for row in second], [5, 6, 7])
        self.assertEqual([row["frame_index"] for row in second], [0, 1, 2])
        self.assertEqual([row["episode_index"] for row in second], [1, 1, 1])
        self.assertEqual([row["task_index"] for row in second], [1, 1, 1])
        self.assertEqual([row["success"] for row in second], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(second[2]["actions"], (np.arange(8) + 1) * 3 / 10, rtol=1e-6)

    def test_episode_metadata_rows_and_schema_stability(self) -> None:
        dataset = self._two_episodes()
        first_path = dataset / "meta/episodes/chunk-000/file-000.parquet"
        second_path = dataset / "meta/episodes/chunk-000/file-001.parquet"
        row = pq.read_table(first_path).to_pylist()[0]
        self.assertEqual(row["episode_index"], 0)
        self.assertEqual(row["tasks"], [TASK_ZERO])
        self.assertEqual(row["length"], 5)
        self.assertEqual((row["data/chunk_index"], row["data/file_index"]), (0, 0))
        self.assertEqual((row["dataset_from_index"], row["dataset_to_index"]), (0, 5))
        for key in STRIPPED_KEYS:
            self.assertEqual(row[f"videos/{key}/chunk_index"], 0)
            self.assertEqual(row[f"videos/{key}/file_index"], 0)
            self.assertEqual(row[f"videos/{key}/from_timestamp"], 0.0)
            self.assertAlmostEqual(row[f"videos/{key}/to_timestamp"], 5 / FPS)
        self.assertEqual(np.asarray(row["stats/actions/mean"]).shape, (8,))
        self.assertEqual(np.asarray(row["stats/joint_position/q50"]).shape, (7,))
        self.assertEqual(np.asarray(row["stats/exterior_image_1_left/mean"]).shape, (3, 1, 1))
        self.assertEqual(row["stats/exterior_image_1_left/count"], [5])
        self.assertEqual(row["stats/actions/count"], [5])
        second = pq.read_table(second_path).to_pylist()[0]
        self.assertEqual(second["episode_index"], 1)
        self.assertEqual(second["tasks"], [TASK_ONE])
        self.assertEqual((second["dataset_from_index"], second["dataset_to_index"]), (5, 8))
        self.assertAlmostEqual(second["videos/exterior_image_1_left/to_timestamp"], 3 / FPS)
        self.assertEqual(_schema_signature(first_path), _schema_signature(second_path))

    def test_global_stats_have_quantiles_and_match_the_frames(self) -> None:
        dataset = self._two_episodes()
        stats = read_json(dataset / "meta" / "stats.json")
        frames = _recorded_frames()
        self.assertEqual(set(stats), set(FEATURE_KEYS))
        for feature, values in stats.items():
            self.assertEqual(set(values), {"min", "max", "mean", "std", "count"} | QUANTILE_KEYS, feature)
            self.assertEqual(values["count"], [8], feature)
        actions = np.stack([frame.action for frame in frames]).astype(np.float64)
        np.testing.assert_allclose(stats["actions"]["mean"], actions.mean(axis=0), rtol=1e-9)
        np.testing.assert_allclose(stats["actions"]["std"], actions.std(axis=0), rtol=1e-9)
        episode_actions = [
            np.stack([make_frame(0, t).action for t in range(5)]),
            np.stack([make_frame(1, t).action for t in range(3)]),
        ]
        q50 = np.minimum(*[np.quantile(e, 0.5, axis=0) for e in episode_actions])
        q99 = np.maximum(*[np.quantile(e, 0.99, axis=0) for e in episode_actions])
        np.testing.assert_allclose(stats["actions"]["q50"], q50, rtol=1e-6)
        np.testing.assert_allclose(stats["actions"]["q99"], q99, rtol=1e-6)
        np.testing.assert_allclose(stats["success"]["mean"], [5.0 / 8.0], rtol=1e-9)
        np.testing.assert_allclose(stats["episode_index"]["mean"], [(0 * 5 + 1 * 3) / 8], rtol=1e-9)
        timestamps = np.concatenate([np.arange(5) / FPS, np.arange(3) / FPS])
        np.testing.assert_allclose(stats["timestamp"]["mean"], [timestamps.mean()], rtol=1e-6)
        exterior = np.stack([frame.images[CAMERA_KEYS[0]] for frame in frames]).astype(np.float64) / 255.0
        mean = np.asarray(stats["exterior_image_1_left"]["mean"])
        self.assertEqual(mean.shape, (3, 1, 1))
        np.testing.assert_allclose(mean[:, 0, 0], exterior.reshape(-1, 3).mean(axis=0), rtol=1e-9)
        self.assertEqual(np.asarray(stats["exterior_image_1_left"]["q01"]).shape, (3, 1, 1))
        self.assertEqual(np.asarray(stats["success"]["q01"]).shape, (1,))

    def test_videos_are_h264_yuv420p_and_decode_approximately(self) -> None:
        dataset = self._two_episodes()
        for camera, key in enumerate(STRIPPED_KEYS):
            path = dataset / f"videos/{key}/chunk-000/file-000.mp4"
            frames, times, facts = read_video(path)
            self.assertEqual((facts["codec"], facts["pix_fmt"]), ("h264", "yuv420p"))
            self.assertEqual((facts["width"], facts["height"]), (W, H))
            self.assertEqual(times, [tick / FPS for tick in range(5)])
            for tick, decoded in enumerate(frames):
                expected = image(0, tick, camera).reshape(-1, 3).mean(axis=0) / 255.0
                observed = decoded.reshape(-1, 3).mean(axis=0) / 255.0
                np.testing.assert_allclose(observed, expected, atol=0.03)

    def test_append_across_sessions_updates_metadata(self) -> None:
        writer = open_writer(self.root, "v3.0")
        record_episode(writer, task="task one", frames=3, success=True)
        writer.close()
        dataset = self._append_second_episode()
        info = read_json(dataset / "meta" / "info.json")
        self.assertEqual((info["total_episodes"], info["total_frames"], info["total_tasks"]), (2, 5, 2))
        self.assertEqual(info["splits"], {"train": "0:2"})
        table = pq.read_table(dataset / "meta" / "tasks.parquet")
        self.assertEqual(table.column("task").to_pylist(), ["task one", "task two"])
        self.assertEqual(table.column("task_index").to_pylist(), [0, 1])
        row = pq.read_table(dataset / "meta/episodes/chunk-000/file-001.parquet").to_pylist()[0]
        self.assertEqual((row["dataset_from_index"], row["dataset_to_index"]), (3, 5))
        stats = read_json(dataset / "meta" / "stats.json")
        self.assertEqual(stats["actions"]["count"], [5])
        self.assertEqual(stats["episode_index"]["mean"], [0.4])

    def test_append_only_adds_shards(self) -> None:
        writer = open_writer(self.root, "v3.0")
        record_episode(writer, task="task one", frames=3, success=True)
        writer.close()
        dataset = self.root / "demo"
        old = snapshot(dataset)
        self._append_second_episode()
        after = snapshot(dataset)
        self.assertEqual(
            set(after) - set(old),
            {
                "meta/episodes/chunk-000/file-001.parquet",
                "data/chunk-000/file-001.parquet",
                "videos/exterior_image_1_left/chunk-000/file-001.mp4",
                "videos/wrist_image_left/chunk-000/file-001.mp4",
                "meta/neodroid/episode_000001.json",
            },
        )
        for unchanged in (
            "data/chunk-000/file-000.parquet",
            "meta/episodes/chunk-000/file-000.parquet",
            "videos/exterior_image_1_left/chunk-000/file-000.mp4",
            "videos/wrist_image_left/chunk-000/file-000.mp4",
        ):
            self.assertEqual(after[unchanged], old[unchanged])
        self.assertEqual(
            _schema_signature(dataset / "meta/episodes/chunk-000/file-000.parquet"),
            _schema_signature(dataset / "meta/episodes/chunk-000/file-001.parquet"),
        )

    def test_third_session_reuses_an_existing_task_index(self) -> None:
        writer = open_writer(self.root, "v3.0")
        record_episode(writer, task="task one", frames=3, success=True)
        writer.close()
        dataset = self._append_second_episode()
        writer = open_writer(self.root, "v3.0")
        self.assertEqual(writer.begin_episode("task two"), 2)
        writer.add_frame(make_frame(2, 0))
        writer.finish_episode(True)
        writer.close()
        third = pq.read_table(dataset / "data/chunk-000/file-002.parquet")
        self.assertEqual(third.column("task_index").to_pylist(), [1])
        self.assertEqual(third.column("index").to_pylist(), [5])
        self.assertEqual(len(pq.read_table(dataset / "meta" / "tasks.parquet").to_pylist()), 2)
        self.assertEqual(read_json(dataset / "meta" / "info.json")["total_episodes"], 3)


if __name__ == "__main__":
    unittest.main()
