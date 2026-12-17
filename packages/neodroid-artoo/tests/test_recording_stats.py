"""Pure-unit tests for the recording statistics helpers."""

from __future__ import annotations

import unittest

import numpy as np
from artoo.recording.frames import (
    ColumnContext,
    camera_layout,
    episode_columns,
    episode_images,
    features_for,
)
from artoo.recording.stats import (
    BASE_KEYS,
    QUANTILE_KEYS,
    aggregate_stats,
    episode_stats,
    numeric_stats,
    serialize_stats,
    stats_from_json,
    video_stats,
)

from tests.recording_helpers import CAMERA_KEYS, CAMERA_SHAPES, H, W, make_frame


def _layout_and_features() -> tuple[dict, dict]:
    return camera_layout(CAMERA_KEYS, CAMERA_SHAPES), features_for(CAMERA_KEYS, CAMERA_SHAPES, 15.0)


class TestStats(unittest.TestCase):
    def test_numeric_stats_shapes_and_values(self) -> None:
        values = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], dtype=np.float32)
        stats = numeric_stats(values, quantiles=False)
        self.assertEqual(set(stats), set(BASE_KEYS))
        self.assertEqual(stats["mean"].shape, (2,))
        np.testing.assert_allclose(stats["mean"], [2.0, 20.0])
        np.testing.assert_allclose(stats["std"], [np.std([1, 2, 3]), np.std([10, 20, 30])])
        np.testing.assert_allclose(stats["min"], [1.0, 10.0])
        np.testing.assert_allclose(stats["max"], [3.0, 30.0])
        np.testing.assert_array_equal(stats["count"], [3])
        scalar = numeric_stats(np.array([0.0, 1.0, 2.0]), quantiles=True)
        self.assertEqual(scalar["mean"].shape, (1,))
        self.assertEqual(scalar["q50"].shape, (1,))
        np.testing.assert_allclose(scalar["q50"], [1.0])
        scalar_one = numeric_stats(np.array([[0.5], [0.5]]), quantiles=True)
        self.assertEqual(scalar_one["mean"].shape, (1,))
        np.testing.assert_allclose(scalar_one["std"], [0.0])

    def test_video_stats_are_channel_scaled_and_shaped(self) -> None:
        frames = [np.full((H, W, 3), (30, 100, 20), dtype=np.uint8) for _ in range(4)]
        stats = video_stats(frames, quantiles=True)
        for key in (*BASE_KEYS, *QUANTILE_KEYS):
            if key != "count":
                self.assertEqual(stats[key].shape, (3, 1, 1), key)
        np.testing.assert_allclose(stats["mean"][:, 0, 0], np.array([30, 100, 20]) / 255.0)
        np.testing.assert_allclose(stats["std"], 0.0, atol=1e-12)
        np.testing.assert_allclose(stats["min"][:, 0, 0], np.array([30, 100, 20]) / 255.0)
        np.testing.assert_array_equal(stats["count"], [4])
        self.assertEqual(set(video_stats(frames, quantiles=False)), set(BASE_KEYS))

    def test_episode_stats_covers_all_features(self) -> None:
        _, features = _layout_and_features()
        frames = [make_frame(0, tick) for tick in range(3)]
        context = ColumnContext(fps=15.0, episode_index=0, task_index=0, first_index=0, success=1.0)
        columns = episode_columns(frames, context)
        videos = episode_images(frames, camera_layout(CAMERA_KEYS, CAMERA_SHAPES))
        stats = episode_stats(columns, videos, features, quantiles=True)
        self.assertEqual(set(stats), set(features))
        self.assertEqual(set(stats["actions"]), set(BASE_KEYS) | set(QUANTILE_KEYS))
        self.assertEqual(stats["actions"]["mean"].shape, (8,))
        self.assertEqual(stats["success"]["mean"].shape, (1,))
        self.assertEqual(stats["wrist_image_left"]["mean"].shape, (3, 1, 1))

    def test_aggregate_stats_is_count_weighted(self) -> None:
        old = {
            "x": {
                "mean": np.array([1.0]),
                "std": np.array([0.0]),
                "min": np.array([1.0]),
                "max": np.array([1.0]),
                "count": np.array([2]),
            }
        }
        new = {
            "x": {
                "mean": np.array([4.0]),
                "std": np.array([0.0]),
                "min": np.array([4.0]),
                "max": np.array([4.0]),
                "count": np.array([3]),
            }
        }
        merged = aggregate_stats([old, new], quantiles=False)
        assert merged is not None
        np.testing.assert_allclose(merged["x"]["mean"], [2.8])
        np.testing.assert_allclose(merged["x"]["std"], [np.sqrt(2.16)])
        np.testing.assert_allclose(merged["x"]["min"], [1.0])
        np.testing.assert_allclose(merged["x"]["max"], [4.0])
        np.testing.assert_array_equal(merged["x"]["count"], [5])
        self.assertIsNone(aggregate_stats([None, None], quantiles=False))
        single = aggregate_stats([None, old], quantiles=False)
        assert single is not None
        np.testing.assert_allclose(single["x"]["mean"], [1.0])

    def test_aggregate_stats_envelopes_quantiles_and_serializes(self) -> None:
        def block(mean: float, count: int) -> dict:
            return {
                "mean": np.array([mean]),
                "std": np.array([0.0]),
                "min": np.array([mean]),
                "max": np.array([mean]),
                "count": np.array([count]),
                **{key: np.array([mean]) for key in QUANTILE_KEYS},
            }

        merged = aggregate_stats([{"x": block(1.0, 2)}, {"x": block(3.0, 2)}], quantiles=True)
        assert merged is not None
        np.testing.assert_allclose(merged["x"]["q01"], [1.0])
        np.testing.assert_allclose(merged["x"]["q99"], [3.0])
        np.testing.assert_allclose(merged["x"]["mean"], [2.0])
        raw = serialize_stats(merged, quantiles=True)
        self.assertIsInstance(raw["x"]["count"][0], int)
        self.assertEqual(raw["x"]["mean"], [2.0])
        back = stats_from_json(raw)
        self.assertEqual(back["x"]["mean"].shape, (1,))
        np.testing.assert_array_equal(back["x"]["count"], [4])


if __name__ == "__main__":
    unittest.main()
