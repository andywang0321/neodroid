"""Pure-unit tests for the recording schema, frame validation, columns and sidecar."""

from __future__ import annotations

import json
import unittest
from dataclasses import FrozenInstanceError

import numpy as np
from artoo.recording.frames import (
    ACTION_SIZE,
    STANDARD_FEATURES,
    ColumnContext,
    EpisodeFrame,
    camera_layout,
    dataset_key,
    episode_columns,
    episode_images,
    feature_difference,
    features_for,
    fps_number,
    frame_problem,
    lookup,
)
from artoo.recording.sidecar import (
    episode_document,
    frame_diagnostic,
    provenance_document,
)

from tests.recording_helpers import (
    CAMERA_KEYS,
    CAMERA_SHAPES,
    STRIPPED_KEYS,
    H,
    W,
    make_frame,
)


def _layout_and_features() -> tuple[dict, dict]:
    return camera_layout(CAMERA_KEYS, CAMERA_SHAPES), features_for(CAMERA_KEYS, CAMERA_SHAPES, 15.0)


class TestFeatures(unittest.TestCase):
    def test_episode_frame_is_frozen_and_warnings_default_empty(self) -> None:
        frame = make_frame(0, 0)
        with self.assertRaises(FrozenInstanceError):
            frame.tick = 5  # type: ignore[misc]
        bare = EpisodeFrame(
            observation=frame.observation,
            action=frame.action,
            images=frame.images,
            tick=0,
            t_capture_ns=0,
            t_apply_ns=0,
            action_mode="joint_velocity",
            raw_action=(),
        )
        self.assertEqual(bare.warnings, ())

    def test_features_follow_the_droid_table_and_standard_columns(self) -> None:
        _, features = _layout_and_features()
        self.assertEqual(
            list(features),
            [
                *STRIPPED_KEYS,
                "joint_position",
                "joint_velocity",
                "gripper_position",
                "actions",
                "success",
                *STANDARD_FEATURES,
            ],
        )
        self.assertEqual(features["exterior_image_1_left"]["dtype"], "video")
        self.assertEqual(features["exterior_image_1_left"]["shape"], [H, W, 3])
        self.assertEqual(features["exterior_image_1_left"]["info"]["video.codec"], "h264")
        self.assertEqual(features["exterior_image_1_left"]["info"]["video.pix_fmt"], "yuv420p")
        self.assertEqual(features["joint_position"]["shape"], [7])
        self.assertEqual(features["joint_velocity"]["shape"], [7])
        self.assertEqual(features["gripper_position"]["shape"], [1])
        self.assertEqual(features["actions"]["shape"], [ACTION_SIZE])
        self.assertEqual(features["success"]["shape"], [1])
        self.assertEqual(features["timestamp"]["dtype"], "float32")
        self.assertEqual(features["frame_index"]["dtype"], "int64")
        self.assertEqual(features["index"]["names"], None)

    def test_feature_shapes_are_parameterised_by_camera_shapes(self) -> None:
        shapes = {"observation/exterior_image_1_left": (720, 1280), "observation/wrist_image_left": (360, 640)}
        features = features_for(CAMERA_KEYS, shapes, 15.0)
        self.assertEqual(features["exterior_image_1_left"]["shape"], [720, 1280, 3])
        self.assertEqual(features["wrist_image_left"]["shape"], [360, 640, 3])
        self.assertEqual(features["exterior_image_1_left"]["info"]["video.height"], 720)
        self.assertEqual(features["wrist_image_left"]["info"]["video.width"], 640)

    def test_camera_layout_normalizes_prefixes_and_rejects_bad_shapes(self) -> None:
        layout = camera_layout(CAMERA_KEYS, CAMERA_SHAPES)
        self.assertEqual(list(layout), list(STRIPPED_KEYS))
        self.assertEqual(layout["exterior_image_1_left"], (H, W))
        self.assertEqual(camera_layout(STRIPPED_KEYS, CAMERA_SHAPES), layout)
        self.assertEqual(
            camera_layout(STRIPPED_KEYS[:1], {STRIPPED_KEYS[0]: (H, W)}), {"exterior_image_1_left": (H, W)}
        )
        with self.assertRaises(ValueError):
            camera_layout(("observation/x",), {})
        with self.assertRaises(ValueError):
            camera_layout(("observation/x",), {"x": (47, 64)})
        with self.assertRaises(ValueError):
            camera_layout(("a", "a"), {"a": (H, W)})
        with self.assertRaises(ValueError):
            camera_layout(("actions",), {"actions": (H, W)})

    def test_feature_difference_reports_schema_changes(self) -> None:
        _, features = _layout_and_features()
        self.assertIsNone(feature_difference(features, features))
        changed = json.loads(json.dumps(features))
        changed["wrist_image_left"]["shape"] = [H, W + 2, 3]
        self.assertIn("wrist_image_left", feature_difference(changed, features))
        missing = dict(features)
        missing.pop("success")
        self.assertIn("success", feature_difference(missing, features))
        extra = {**features, "bonus": {"dtype": "float32", "shape": [1]}}
        self.assertIn("bonus", feature_difference(extra, features))

    def test_dataset_key_lookup_fps_number(self) -> None:
        self.assertEqual(dataset_key("observation/wrist_image_left"), "wrist_image_left")
        self.assertEqual(dataset_key("observation.joint_position"), "joint_position")
        self.assertEqual(dataset_key("gripper_position"), "gripper_position")
        mapping = {"observation/a": 1, "b": 2, "observation.c": 3}
        self.assertEqual(lookup(mapping, "a"), 1)
        self.assertEqual(lookup(mapping, "b"), 2)
        self.assertEqual(lookup(mapping, "c"), 3)
        self.assertIsNone(lookup(mapping, "missing"))
        self.assertEqual(fps_number(15.0), 15)
        self.assertIsInstance(fps_number(15.0), int)
        self.assertEqual(fps_number(12.5), 12.5)


class TestFrameValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.layout = camera_layout(CAMERA_KEYS, CAMERA_SHAPES)
        self.frame = make_frame(0, 0)

    def _replace(self, **changes: object) -> EpisodeFrame:
        return EpisodeFrame(**{**self.frame.__dict__, **changes})  # type: ignore[arg-type]

    def test_valid_frame_has_no_problem(self) -> None:
        self.assertIsNone(frame_problem(self.frame, self.layout))
        stripped = EpisodeFrame(
            observation={key.replace("joint_", "joint_"): value for key, value in self.frame.observation.items()},
            action=self.frame.action,
            images={"exterior_image_1_left": self.frame.images[CAMERA_KEYS[0]]},
            tick=0,
            t_capture_ns=0,
            t_apply_ns=0,
            action_mode="joint_velocity",
            raw_action=(0.0,),
        )
        self.assertIsNotNone(frame_problem(stripped, self.layout))  # missing second camera
        with_second = EpisodeFrame(
            **{
                **stripped.__dict__,
                "images": {**stripped.images, "wrist_image_left": self.frame.images[CAMERA_KEYS[1]]},
            }
        )
        self.assertIsNone(frame_problem(with_second, self.layout))

    def test_frame_problem_names_missing_and_malformed_parts(self) -> None:
        self.assertIsNotNone(frame_problem("not a frame", self.layout))
        missing_camera = dict(self.frame.images)
        missing_camera.pop(CAMERA_KEYS[0])
        self.assertIn("exterior_image_1_left", frame_problem(self._replace(images=missing_camera), self.layout))
        bad_image = {**self.frame.images, CAMERA_KEYS[0]: np.zeros((H, W, 3), dtype=np.float32)}
        self.assertIn("uint8", frame_problem(self._replace(images=bad_image), self.layout))
        self.assertIn("action", frame_problem(self._replace(action=np.zeros(7, dtype=np.float32)), self.layout))
        self.assertIn("finite", frame_problem(self._replace(action=np.full(8, np.nan, dtype=np.float32)), self.layout))
        bad_obs = {**self.frame.observation, "joint_position": np.zeros(6, dtype=np.float32)}
        self.assertIn("joint_position", frame_problem(self._replace(observation=bad_obs), self.layout))
        self.assertIn("tick", frame_problem(self._replace(tick=1.5), self.layout))
        self.assertIn("action_mode", frame_problem(self._replace(action_mode=""), self.layout))
        self.assertIn("raw_action", frame_problem(self._replace(raw_action=(1.0, float("inf"))), self.layout))
        self.assertIn("warnings", frame_problem(self._replace(warnings=("ok", 3)), self.layout))

    def test_joint_target_is_optional_but_checked_when_present(self) -> None:
        without = {key: value for key, value in self.frame.observation.items() if key != "joint_target"}
        self.assertIsNone(frame_problem(self._replace(observation=without), self.layout))
        bad = {**self.frame.observation, "joint_target": np.zeros(3, dtype=np.float32)}
        self.assertIn("joint_target", frame_problem(self._replace(observation=bad), self.layout))


class TestColumns(unittest.TestCase):
    def test_episode_columns_carry_values_and_standard_columns(self) -> None:
        frames = [make_frame(1, tick) for tick in range(3)]
        context = ColumnContext(fps=15.0, episode_index=4, task_index=2, first_index=10, success=1.0)
        columns = episode_columns(frames, context)
        self.assertEqual(columns["joint_position"].shape, (3, 7))
        self.assertEqual(columns["gripper_position"].shape, (3, 1))
        self.assertEqual(columns["actions"].shape, (3, 8))
        self.assertEqual(columns["joint_position"].dtype, np.float32)
        np.testing.assert_allclose(columns["joint_position"][:, 0], [1.0, 1.1, 1.2], rtol=1e-6)
        np.testing.assert_array_equal(columns["timestamp"], np.array([0.0, 1 / 15, 2 / 15], dtype=np.float32))
        np.testing.assert_array_equal(columns["frame_index"], [0, 1, 2])
        np.testing.assert_array_equal(columns["episode_index"], [4, 4, 4])
        np.testing.assert_array_equal(columns["index"], [10, 11, 12])
        np.testing.assert_array_equal(columns["task_index"], [2, 2, 2])
        np.testing.assert_array_equal(columns["success"], [1.0, 1.0, 1.0])

    def test_episode_images_uses_normalized_camera_keys(self) -> None:
        frames = [make_frame(0, tick) for tick in range(2)]
        images = episode_images(frames, camera_layout(CAMERA_KEYS, CAMERA_SHAPES))
        self.assertEqual(list(images), list(STRIPPED_KEYS))
        self.assertEqual(images["exterior_image_1_left"][1].shape, (H, W, 3))
        self.assertTrue(np.array_equal(images["wrist_image_left"][0], frames[0].images[CAMERA_KEYS[1]]))


class TestSidecar(unittest.TestCase):
    def test_frame_diagnostic_records_timing_raw_action_and_target(self) -> None:
        frame = make_frame(2, 3, warnings=("ik_failure",))
        diagnostic = frame_diagnostic(frame)
        self.assertEqual(diagnostic["tick"], 203)
        self.assertEqual(diagnostic["t_capture_ns"], frame.t_capture_ns)
        self.assertEqual(diagnostic["t_apply_ns"], frame.t_apply_ns)
        self.assertEqual(diagnostic["dt_ns"], frame.t_apply_ns - frame.t_capture_ns)
        self.assertEqual(diagnostic["action_mode"], "joint_velocity")
        self.assertEqual(diagnostic["raw_action"], [float(i) for i in range(8)])
        self.assertEqual(diagnostic["warnings"], ["ik_failure"])
        np.testing.assert_allclose(diagnostic["joint_target"], [2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5])

    def test_documents_carry_provenance_and_diagnostics(self) -> None:
        frames = [make_frame(0, tick) for tick in range(2)]
        document = episode_document(
            name="demo",
            fmt="v3.0",
            episode_index=1,
            task="pick up the block",
            success=1.0,
            frames=frames,
            created_at="2026-12-16T00:00:00Z",
            provenance={"station": "fake"},
        )
        self.assertEqual(document["episode_index"], 1)
        self.assertEqual(document["frames"], 2)
        self.assertEqual(document["task"], "pick up the block")
        self.assertEqual(document["success"], 1.0)
        self.assertEqual(document["provenance"], {"station": "fake"})
        self.assertEqual(len(document["diagnostics"]), 2)
        provenance = provenance_document(
            name="demo",
            fmt="v3.0",
            fps=15.0,
            camera_keys=list(STRIPPED_KEYS),
            camera_shapes=CAMERA_SHAPES,
            provenance={"station": "fake"},
            created_at="2026-12-16T00:00:00Z",
        )
        self.assertEqual(provenance["dataset"], "demo")
        self.assertEqual(provenance["camera_shapes"]["exterior_image_1_left"], [H, W])
        self.assertEqual(provenance["created_at"], "2026-12-16T00:00:00Z")


if __name__ == "__main__":
    unittest.main()

if __name__ == "__main__":
    unittest.main()
