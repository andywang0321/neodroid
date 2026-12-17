"""The mock station's manifest is the contract §5 manifest built from the config."""

from __future__ import annotations

import unittest
from dataclasses import replace

from artoo.config import MockConfig
from artoo.manifest import build_manifest, manifest_dict
from neodroid_protocol.manifest import manifest_from_dict, manifest_to_dict, validate_manifest

ACTION_NAMES = (
    "joint_velocity_1",
    "joint_velocity_2",
    "joint_velocity_3",
    "joint_velocity_4",
    "joint_velocity_5",
    "joint_velocity_6",
    "joint_velocity_7",
    "gripper_position",
)
OBSERVATION_KEYS = (
    "observation/joint_position",
    "observation/joint_velocity",
    "observation/gripper_position",
    "observation/joint_target",
)
DIAGNOSTIC_KEYS = (
    "neodroid/tick",
    "neodroid/t_capture_ns",
    "neodroid/dt_ns",
    "neodroid/request_seq",
    "neodroid/prev_action_seq",
    "neodroid/prev_action_t_apply_ns",
)
CAMERA_KEYS = (
    "observation/wrist_image_left",
    "observation/exterior_image_1_left",
)


class TestBuildManifest(unittest.TestCase):
    def test_default_manifest_is_valid(self) -> None:
        self.assertEqual(validate_manifest(build_manifest(MockConfig())), [])

    def test_station_identity_and_capabilities(self) -> None:
        manifest = build_manifest(MockConfig())
        self.assertEqual(manifest.station, "mock")
        self.assertEqual(manifest.api_version, "2.0")
        self.assertEqual(manifest.capabilities, ("reset", "step", "spec"))

    def test_rate_comes_from_the_config(self) -> None:
        manifest = build_manifest(replace(MockConfig(), rate_hz=30.0))
        self.assertEqual(manifest.rate_hz, 30.0)

    def test_action_modes(self) -> None:
        manifest = build_manifest(MockConfig())
        self.assertEqual(tuple(manifest.action_modes), ("joint_velocity",))
        mode = manifest.action_modes["joint_velocity"]
        self.assertEqual(mode.shape, (8,))
        self.assertEqual(mode.dtype, "float32")
        self.assertEqual(mode.names, ACTION_NAMES)
        self.assertEqual((mode.frame, mode.normalization), ("joint", "max_abs"))
        self.assertEqual(mode.scales, (0.2,) * 7)

    def test_recording_is_off_for_the_mock(self) -> None:
        manifest = build_manifest(MockConfig())
        self.assertEqual(manifest.recording.formats, ())
        self.assertEqual(manifest.recording.datasets_port, 0)

    def test_observation_specs(self) -> None:
        manifest = build_manifest(MockConfig())
        self.assertEqual(tuple(manifest.observations), OBSERVATION_KEYS)
        self.assertEqual(manifest.observations["observation/joint_position"].shape, (7,))
        self.assertEqual(manifest.observations["observation/joint_target"].shape, (7,))
        self.assertEqual(manifest.observations["observation/gripper_position"].shape, (1,))
        for spec in manifest.observations.values():
            self.assertEqual(spec.dtype, "float32")

    def test_diagnostic_specs(self) -> None:
        manifest = build_manifest(MockConfig())
        self.assertEqual(tuple(manifest.diagnostics), DIAGNOSTIC_KEYS)
        for spec in manifest.diagnostics.values():
            self.assertEqual(spec.shape, ())
            self.assertEqual(spec.dtype, "int64")

    def test_cameras_use_the_configured_size(self) -> None:
        manifest = build_manifest(replace(MockConfig(), image_width=640, image_height=360))
        self.assertEqual(tuple(manifest.cameras), CAMERA_KEYS)
        for camera in manifest.cameras.values():
            self.assertEqual((camera.width, camera.height, camera.encoding), (640, 360, "rgb8"))

    def test_build_info(self) -> None:
        build = build_manifest(MockConfig()).build
        self.assertEqual(set(build), {"artoo", "protocol", "station_config"})
        self.assertEqual(build["protocol"], "2.0")


class TestManifestDict(unittest.TestCase):
    def test_dict_round_trips_through_the_protocol_package(self) -> None:
        manifest = build_manifest(MockConfig())
        self.assertEqual(manifest_from_dict(manifest_to_dict(manifest)), manifest)

    def test_manifest_dict_matches_build_manifest(self) -> None:
        config = replace(MockConfig(), rate_hz=12.5, image_width=100, image_height=50)
        self.assertEqual(manifest_dict(config), manifest_to_dict(build_manifest(config)))


if __name__ == "__main__":
    unittest.main()
