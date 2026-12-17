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
