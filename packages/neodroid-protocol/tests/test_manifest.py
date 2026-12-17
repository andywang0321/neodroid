"""Manifest serialisation and validation tests (contract §5, §10, §11)."""

from __future__ import annotations

import copy
import dataclasses
import unittest
from typing import Any

from neodroid_protocol.manifest import manifest_from_dict, manifest_to_dict, validate_manifest
from neodroid_protocol.types import CameraSpec, RecordingSpec, ValueSpec

from .support import sample_action_modes, sample_manifest, sample_manifest_dict


def _without(data: dict[str, Any], *path: str) -> dict[str, Any]:
    clone = copy.deepcopy(data)
    target: Any = clone
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    return clone


def _with(data: dict[str, Any], path: tuple[str, ...], value: Any) -> dict[str, Any]:
    clone = copy.deepcopy(data)
    target: Any = clone
    for key in path[:-1]:
        target = target.setdefault(key, {})
    target[path[-1]] = value
    return clone


def _manifest_with(**changes: Any) -> Any:
    return dataclasses.replace(sample_manifest(), **changes)


def _modes_with(**changes: Any) -> dict[str, Any]:
    modes = sample_action_modes()
    first = dataclasses.replace(modes["joint_velocity"], **changes)
    return {**modes, "joint_velocity": first}


class TestManifestSerialisation(unittest.TestCase):
    def test_manifest_to_dict_matches_contract(self) -> None:
        self.assertEqual(manifest_to_dict(sample_manifest()), sample_manifest_dict())

    def test_manifest_from_dict_matches_contract(self) -> None:
        self.assertEqual(manifest_from_dict(sample_manifest_dict()), sample_manifest())

    def test_dict_round_trip(self) -> None:
        data = sample_manifest_dict()
        self.assertEqual(manifest_to_dict(manifest_from_dict(data)), data)

    def test_unknown_top_level_keys_are_ignored(self) -> None:
        data = dict(sample_manifest_dict(), extra={"future": True})
        self.assertEqual(manifest_from_dict(data), sample_manifest())
        self.assertNotIn("extra", manifest_to_dict(manifest_from_dict(data)))


class TestManifestFromDictRejectsMalformed(unittest.TestCase):
    def test_non_object_input_rejected(self) -> None:
        for bad in ([], "manifest", 1, None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                manifest_from_dict(bad)  # type: ignore[arg-type]

    def test_missing_top_level_keys_rejected(self) -> None:
        for key in sample_manifest_dict():
            with self.subTest(key=key), self.assertRaises(ValueError):
                manifest_from_dict(_without(sample_manifest_dict(), key))

    def test_missing_nested_keys_rejected(self) -> None:
        paths = (
            ("action_modes", "joint_velocity", "shape"),
            ("action_modes", "joint_velocity", "dtype"),
            ("action_modes", "joint_velocity", "names"),
            ("action_modes", "joint_velocity", "frame"),
            ("action_modes", "joint_velocity", "normalization"),
            ("action_modes", "joint_velocity", "scales"),
            ("observations", "observation/joint_position", "shape"),
            ("diagnostics", "neodroid/tick", "dtype"),
            ("cameras", "observation/wrist_image_left", "width"),
            ("cameras", "observation/wrist_image_left", "height"),
            ("cameras", "observation/wrist_image_left", "encoding"),
            ("recording", "formats"),
            ("recording", "datasets_port"),
        )
        for path in paths:
            with self.subTest(path=path), self.assertRaises(ValueError):
                manifest_from_dict(_without(sample_manifest_dict(), *path))

    def _assert_rejects(self, cases: tuple[tuple[tuple[str, ...], Any], ...]) -> None:
        for path, value in cases:
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                manifest_from_dict(_with(sample_manifest_dict(), path, value))

    def test_wrong_scalar_types_rejected(self) -> None:
        self._assert_rejects(
            (
                (("station",), 5),
                (("api_version",), None),
                (("rate_hz",), "15.0"),
                (("rate_hz",), True),
                (("capabilities",), "reset"),
                (("capabilities",), [1]),
                (("observations",), []),
                (("diagnostics", "neodroid/x", "dtype"), 7),
                (("cameras",), []),
                (("cameras", "cam/x", "width"), "320"),
                (("cameras", "cam/x", "height"), 180.5),
                (("cameras", "cam/x", "encoding"), 0),
                (("recording",), []),
                (("build",), []),
                (("build", "artoo"), 5),
            )
        )

    def test_wrong_action_mode_types_rejected(self) -> None:
        self._assert_rejects(
            (
                (("action_modes",), []),
                (("action_modes", "joint_velocity"), []),
                (("action_modes", "joint_velocity", "shape"), "8"),
                (("action_modes", "joint_velocity", "shape"), [8.0]),
                (("action_modes", "joint_velocity", "shape"), [True]),
                (("action_modes", "joint_velocity", "dtype"), 8),
                (("action_modes", "joint_velocity", "names"), [1]),
                (("action_modes", "joint_velocity", "scales"), "0.2"),
                (("action_modes", "joint_velocity", "scales"), [True]),
                (("observations", "obs/x"), {"shape": "7", "dtype": "float32"}),
                (("recording", "formats"), "v2.1"),
                (("recording", "formats"), [1]),
                (("recording", "datasets_port"), "9091"),
            )
        )


class TestValidateManifest(unittest.TestCase):
    def test_valid_manifest_has_no_problems(self) -> None:
        self.assertEqual(validate_manifest(sample_manifest()), [])

    def test_unknown_dtype_flagged(self) -> None:
        cases = (
            _manifest_with(action_modes=_modes_with(dtype="float16")),
            _manifest_with(observations={"obs/x": ValueSpec(shape=(7,), dtype="float16")}),
            _manifest_with(diagnostics={"neodroid/x": ValueSpec(shape=(), dtype="float16")}),
        )
        for manifest in cases:
            problems = validate_manifest(manifest)
            self.assertEqual(len(problems), 1)
            self.assertIn("float16", problems[0])

    def test_non_positive_shape_flagged(self) -> None:
        cases = (
            _manifest_with(action_modes=_modes_with(shape=(-1,), names=("a",))),
            _manifest_with(action_modes=_modes_with(shape=(0,), names=())),
            _manifest_with(observations={"obs/x": ValueSpec(shape=(7, 0), dtype="float32")}),
        )
        for manifest in cases:
            problems = validate_manifest(manifest)
            self.assertTrue(any("shape" in problem for problem in problems))

    def test_empty_station_flagged(self) -> None:
        problems = validate_manifest(_manifest_with(station=""))
        self.assertEqual(len(problems), 1)
        self.assertIn("station", problems[0])

    def test_empty_api_version_flagged(self) -> None:
        problems = validate_manifest(_manifest_with(api_version=""))
        self.assertEqual(len(problems), 1)
        self.assertIn("api_version", problems[0])

    def test_non_positive_or_non_finite_rate_flagged(self) -> None:
        for rate in (0.0, -15.0, float("nan"), float("inf")):
            with self.subTest(rate=rate):
                problems = validate_manifest(_manifest_with(rate_hz=rate))
                self.assertEqual(len(problems), 1)
                self.assertIn("rate_hz", problems[0])

    def test_bad_camera_encoding_flagged(self) -> None:
        cameras = {"observation/wrist_image_left": CameraSpec(width=320, height=180, encoding="gray8")}
        problems = validate_manifest(_manifest_with(cameras=cameras))
        self.assertEqual(len(problems), 1)
        self.assertIn("gray8", problems[0])

    def test_empty_action_modes_flagged(self) -> None:
        problems = validate_manifest(_manifest_with(action_modes={}))
        self.assertEqual(len(problems), 1)
        self.assertIn("action_modes", problems[0])

    def test_bad_action_mode_fields_flagged(self) -> None:
        cases = (
            _modes_with(names=("joint_velocity_1",)),
            _modes_with(names=("", "b", "c", "d", "e", "f", "g", "h")),
            _modes_with(names=("a", "a", "c", "d", "e", "f", "g", "h")),
            _modes_with(frame="world"),
            _modes_with(normalization="l1"),
            _modes_with(scales=(0.2,)),
            _modes_with(scales=(0.2, 0.2, 0.2, 0.2, 0.2, 0.2, -0.2)),
            _modes_with(shape=(8, 1)),
        )
        for modes in cases:
            with self.subTest(modes=modes):
                problems = validate_manifest(_manifest_with(action_modes=modes))
                self.assertTrue(problems)
                self.assertTrue(all("action_modes" in problem for problem in problems))

    def test_bad_recording_spec_flagged(self) -> None:
        for recording in (RecordingSpec(formats=("v4.0",)), RecordingSpec(datasets_port=70000)):
            with self.subTest(recording=recording):
                problems = validate_manifest(_manifest_with(recording=recording))
                self.assertEqual(len(problems), 1)
                self.assertIn("recording", problems[0])

    def test_multiple_problems_accumulate(self) -> None:
        manifest = _manifest_with(station="", rate_hz=0.0)
        problems = validate_manifest(manifest)
        self.assertGreaterEqual(len(problems), 2)
        self.assertTrue(all(isinstance(problem, str) and problem for problem in problems))


if __name__ == "__main__":
    unittest.main()
