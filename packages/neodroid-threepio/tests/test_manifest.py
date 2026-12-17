"""Client-side manifest checks (contract §5, §11)."""

from __future__ import annotations

import unittest
from typing import Any

import threepio
from threepio.manifest import manifest_from_welcome, parse_manifest

from . import support


def broken(**changes: Any) -> dict[str, Any]:
    """A manifest dict with top-level fields replaced."""
    data = support.manifest_dict()
    data.update(changes)
    return data


class TestValidManifest(unittest.TestCase):
    def test_parses_the_contract_manifest(self) -> None:
        manifest = parse_manifest(support.manifest_dict())
        self.assertEqual(manifest.station, "mock")
        self.assertEqual(manifest.rate_hz, 15.0)
        self.assertEqual(manifest.action_modes["joint_velocity"].shape, (8,))
        self.assertEqual(manifest.cameras["observation/wrist_image_left"].width, 4)

    def test_parses_the_welcome_envelope(self) -> None:
        message = {"type": "welcome", "api_version": "2.0", "manifest": support.manifest_dict()}
        manifest = manifest_from_welcome(message)
        self.assertEqual(manifest.api_version, "2.0")


class TestManifestRejection(unittest.TestCase):
    def assert_rejected(self, data: dict[str, Any]) -> None:
        with self.assertRaises(threepio.ProtocolError):
            parse_manifest(data)

    def test_unknown_dtype(self) -> None:
        data = support.manifest_dict()
        data["observations"]["observation/joint_position"]["dtype"] = "float16"
        self.assert_rejected(data)

    def test_negative_shape(self) -> None:
        data = support.manifest_dict()
        data["observations"]["observation/joint_position"]["shape"] = [-7]
        self.assert_rejected(data)

    def test_bad_camera_encoding(self) -> None:
        data = support.manifest_dict()
        data["cameras"]["observation/wrist_image_left"]["encoding"] = "bgr8"
        self.assert_rejected(data)

    def test_a_mode_with_a_bad_shape_is_rejected(self) -> None:
        data = support.manifest_dict()
        data["action_modes"]["joint_velocity"]["shape"] = [7]
        self.assert_rejected(data)

    def test_missing_client_diagnostic(self) -> None:
        data = support.manifest_dict()
        del data["diagnostics"]["neodroid/dt_ns"]
        self.assert_rejected(data)

    def test_diagnostic_is_not_a_scalar_int64(self) -> None:
        data = support.manifest_dict()
        data["diagnostics"]["neodroid/tick"]["dtype"] = "float32"
        self.assert_rejected(data)
        data = support.manifest_dict()
        data["diagnostics"]["neodroid/tick"]["shape"] = [1]
        self.assert_rejected(data)

    def test_camera_has_a_non_positive_dimension(self) -> None:
        data = support.manifest_dict()
        data["cameras"]["observation/wrist_image_left"]["width"] = 0
        self.assert_rejected(data)
        data = support.manifest_dict()
        data["cameras"]["observation/wrist_image_left"]["height"] = -4
        self.assert_rejected(data)

    def test_malformed_manifest_is_wrapped(self) -> None:
        self.assert_rejected({"station": "mock"})
        self.assert_rejected(broken(action_modes="not an object"))

    def test_non_finite_rate_is_rejected(self) -> None:
        data = support.manifest_dict()
        data["rate_hz"] = float("nan")
        self.assert_rejected(data)


class TestActionModeManifest(unittest.TestCase):
    def test_exposes_action_modes_with_their_specs(self) -> None:
        manifest = parse_manifest(support.manifest_dict())
        joint = manifest.action_modes["joint_velocity"]
        self.assertEqual((joint.shape, joint.frame, joint.normalization), ((8,), "joint", "max_abs"))
        cartesian = manifest.action_modes["cartesian_velocity"]
        self.assertEqual(cartesian.shape, (7,))
        self.assertEqual(cartesian.frame, "base")
        self.assertEqual(cartesian.normalization, "l2")
        self.assertEqual(cartesian.scales, (0.075, 0.075, 0.075, 0.15, 0.15, 0.15))
        self.assertEqual(cartesian.names[-1], "gripper_position")

    def test_exposes_the_recording_block(self) -> None:
        manifest = parse_manifest(support.manifest_dict())
        self.assertEqual(manifest.recording.formats, ("v2.1", "v3.0"))
        self.assertEqual(manifest.recording.datasets_port, 9091)

    def test_a_joint_only_mock_manifest_is_accepted(self) -> None:
        data = support.manifest_dict()
        del data["action_modes"]["cartesian_velocity"]
        data["capabilities"] = ["reset", "step", "spec"]
        data["recording"] = {"formats": [], "datasets_port": 0}
        manifest = parse_manifest(data)
        self.assertNotIn("cartesian_velocity", manifest.action_modes)
        self.assertEqual(manifest.recording.formats, ())
        self.assertEqual(manifest.recording.datasets_port, 0)

    def test_missing_default_action_mode_is_rejected(self) -> None:
        data = support.manifest_dict()
        del data["action_modes"]["joint_velocity"]
        with self.assertRaises(threepio.ProtocolError):
            parse_manifest(data)

    def test_joint_mode_must_be_eight_wide(self) -> None:
        data = support.manifest_dict()
        mode = data["action_modes"]["joint_velocity"]
        mode["shape"] = [9]
        mode["names"] = [f"joint_velocity_{index}" for index in range(1, 9)] + ["gripper_position"]
        mode["scales"] = [0.2] * 8
        with self.assertRaises(threepio.ProtocolError):
            parse_manifest(data)

    def test_cartesian_mode_must_be_seven_wide(self) -> None:
        data = support.manifest_dict()
        mode = data["action_modes"]["cartesian_velocity"]
        mode["shape"] = [8]
        mode["names"] = list(mode["names"]) + ["extra"]
        mode["scales"] = [0.1] * 7
        with self.assertRaises(threepio.ProtocolError):
            parse_manifest(data)

    def test_mode_names_must_match_the_shape(self) -> None:
        data = support.manifest_dict()
        data["action_modes"]["joint_velocity"]["names"] = ["joint_velocity_1"]
        with self.assertRaises(threepio.ProtocolError):
            parse_manifest(data)


class TestRecordingManifest(unittest.TestCase):
    def assert_rejected(self, data: dict[str, Any]) -> None:
        with self.assertRaises(threepio.ProtocolError):
            parse_manifest(data)

    def test_record_capability_requires_formats(self) -> None:
        data = support.manifest_dict()
        data["recording"] = {"formats": [], "datasets_port": 0}
        data["capabilities"] = ["reset", "step", "spec", "record"]
        self.assert_rejected(data)

    def test_formats_require_the_record_capability(self) -> None:
        data = support.manifest_dict()
        data["capabilities"] = ["reset", "step", "spec", "datasets"]
        self.assert_rejected(data)

    def test_datasets_capability_requires_a_port(self) -> None:
        data = support.manifest_dict()
        data["recording"] = {"formats": ["v3.0"], "datasets_port": 0}
        data["capabilities"] = ["reset", "step", "spec", "record", "datasets"]
        self.assert_rejected(data)

    def test_positive_port_requires_the_datasets_capability(self) -> None:
        data = support.manifest_dict()
        data["capabilities"] = ["reset", "step", "spec", "record"]
        self.assert_rejected(data)

    def test_malformed_recording_block_is_rejected(self) -> None:
        data = support.manifest_dict()
        data["recording"] = {"formats": ["v3.0"]}
        self.assert_rejected(data)
        data = support.manifest_dict()
        data["recording"] = {"formats": ["v9.9"], "datasets_port": 9091}
        self.assert_rejected(data)


class TestWelcomeRejection(unittest.TestCase):
    def test_incompatible_welcome_version(self) -> None:
        message = {"type": "welcome", "api_version": "1.0", "manifest": support.manifest_dict()}
        with self.assertRaises(threepio.ProtocolError):
            manifest_from_welcome(message)

    def test_incompatible_manifest_version(self) -> None:
        data = support.manifest_dict()
        data["api_version"] = "1.0"
        message = {"type": "welcome", "api_version": "2.0", "manifest": data}
        with self.assertRaises(threepio.ProtocolError):
            manifest_from_welcome(message)

    def test_welcome_must_carry_a_manifest(self) -> None:
        with self.assertRaises(threepio.ProtocolError):
            manifest_from_welcome({"type": "welcome", "api_version": "2.0"})

    def test_non_welcome_message_is_rejected(self) -> None:
        with self.assertRaises(threepio.ProtocolError):
            manifest_from_welcome({"type": "observation", "api_version": "2.0", "manifest": {}})


if __name__ == "__main__":
    unittest.main()
