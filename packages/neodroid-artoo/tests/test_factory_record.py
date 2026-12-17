"""The factory and config carry ``record_width``/``record_height`` to the cameras.

Both backends must receive the record dimensions (defaults 1280x720), and the
TOML camera table must parse them into ``CameraConfig`` and ``StationSettings``.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from artoo.cli import station_settings
from artoo.config import POLICY_CAMERA_KEYS, CameraConfig, parse_station_config
from artoo.factory import build_ports

from tests.doubles import station_config


def _modules(calls: dict[str, dict[str, object]]) -> dict[str, object]:
    def spy(name: str) -> object:
        def factory(**kwargs: object) -> object:
            calls[name] = kwargs
            return object()

        return factory

    return {
        "artoo.hardware.fake_arm": SimpleNamespace(FakeArm=spy("fake_arm")),
        "artoo.hardware.franky_arm": SimpleNamespace(FrankyArm=spy("franky_arm")),
        "artoo.hardware.null_gripper": SimpleNamespace(NullGripper=spy("gripper")),
        "artoo.hardware.robotiq_gripper": SimpleNamespace(RobotiqGripper=spy("robotiq_gripper")),
        "artoo.cameras.fake": SimpleNamespace(FakeCamera=spy("fake_camera")),
        "artoo.cameras.zed": SimpleNamespace(ZedCamera=spy("zed_camera")),
    }


class TestFactoryRecordWiring(unittest.TestCase):
    def test_record_dimensions_reach_the_fake_and_zed_camera_constructors(self) -> None:
        calls: dict[str, dict[str, object]] = {}
        modules = _modules(calls)
        fake_cameras = {
            key: CameraConfig(backend="fake", width=80, height=60, record_width=640, record_height=360)
            for key in POLICY_CAMERA_KEYS
        }
        with mock.patch("artoo.factory.importlib.import_module", side_effect=modules.__getitem__):
            self.assertIsNotNone(build_ports(station_config(cameras=fake_cameras)).ports)
        self.assertEqual(calls["fake_camera"], {"width": 80, "height": 60, "record_width": 640, "record_height": 360})
        zed_cameras = {
            key: CameraConfig(backend="zed", serial=index, width=80, height=60, record_width=640, record_height=360)
            for index, key in enumerate(POLICY_CAMERA_KEYS)
        }
        calls.clear()
        with mock.patch("artoo.factory.importlib.import_module", side_effect=modules.__getitem__):
            self.assertIsNotNone(build_ports(station_config(cameras=zed_cameras)).ports)
        self.assertEqual(
            calls["zed_camera"],
            {"serial": 1, "width": 80, "height": 60, "record_width": 640, "record_height": 360},
        )

    def test_default_record_dimensions_are_1280_by_720(self) -> None:
        calls: dict[str, dict[str, object]] = {}
        with mock.patch("artoo.factory.importlib.import_module", side_effect=_modules(calls).__getitem__):
            self.assertIsNotNone(build_ports(station_config()).ports)
        self.assertEqual(
            calls["fake_camera"], {"width": 320, "height": 180, "record_width": 1280, "record_height": 720}
        )


class TestRecordConfig(unittest.TestCase):
    def test_toml_record_dimensions_become_camera_configs_and_station_settings(self) -> None:
        raw = {
            "cameras": {
                key: {"backend": "fake", "width": 80, "height": 60, "record_width": 640, "record_height": 360}
                for key in POLICY_CAMERA_KEYS
            }
        }
        config, problems = parse_station_config(raw)
        self.assertEqual(problems, [])
        assert config is not None
        for key in POLICY_CAMERA_KEYS:
            self.assertEqual((config.cameras[key].record_width, config.cameras[key].record_height), (640, 360))
        self.assertEqual(dict(station_settings(config).record_sizes), {key: (640, 360) for key in POLICY_CAMERA_KEYS})

    def test_record_dimensions_default_to_1280_by_720(self) -> None:
        raw = {"cameras": {key: {"backend": "fake"} for key in POLICY_CAMERA_KEYS}}
        config, problems = parse_station_config(raw)
        self.assertEqual(problems, [])
        assert config is not None
        for key in POLICY_CAMERA_KEYS:
            self.assertEqual((config.cameras[key].record_width, config.cameras[key].record_height), (1280, 720))


if __name__ == "__main__":
    unittest.main()
