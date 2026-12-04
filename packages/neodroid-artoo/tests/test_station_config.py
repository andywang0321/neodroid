"""StationConfig: TOML loading and validation return values, not exceptions."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from artoo import droid
from artoo.config import (
    POLICY_CAMERA_KEYS,
    CameraConfig,
    GripperConfig,
    RobotConfig,
    ServerConfig,
    StationConfig,
    load_config,
    parse_station_config,
    station_config_problems,
)

from tests.doubles import fake_cameras, station_config

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "examples" / "artoo.fake.toml"

FULL_TOML = """
[server]
host = "0.0.0.0"
port = 9091
rate_hz = 30.0
action_timeout_s = 1.5

[robot]
backend = "fake"
ip = "10.0.0.1"
reset_on_start = false
reset_relative_dynamics = 0.5
payload_mass_kg = 0.5
payload_com_m = [0.1, 0.2, 0.3]

[cameras]
"observation/wrist_image_left" = { backend = "fake", serial = 1, width = 640, height = 360 }
"observation/exterior_image_1_left" = { backend = "fake", serial = 2, width = 320, height = 180 }
"""


class TempConfigCase(unittest.TestCase):
    """A test case with a private directory for generated TOML files."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def write(self, text: str, name: str = "artoo.toml") -> Path:
        path = self.directory / name
        path.write_text(text, encoding="utf-8")
        return path


class TestExampleConfig(unittest.TestCase):
    def test_example_file_exists(self) -> None:
        self.assertTrue(EXAMPLE.is_file(), f"missing {EXAMPLE}")

    def test_example_config_is_valid_and_runs_on_a_dev_machine(self) -> None:
        loaded = load_config(EXAMPLE)
        self.assertEqual(loaded.problems, ())
        self.assertIsNotNone(loaded.config)
        config = loaded.config
        assert config is not None
        self.assertEqual(station_config_problems(config), [])
        self.assertEqual((config.server.host, config.server.port), ("127.0.0.1", 9090))
        self.assertEqual(config.server.rate_hz, 15.0)
        self.assertEqual(config.robot.backend, "fake")
        self.assertEqual(tuple(config.cameras), POLICY_CAMERA_KEYS)
        for camera in config.cameras.values():
            self.assertEqual((camera.backend, camera.width, camera.height), ("fake", 320, 180))
        self.assertEqual(config.gripper.backend, "null")


class TestLoadConfig(TempConfigCase):
    def test_full_toml_overrides_every_section(self) -> None:
        loaded = load_config(self.write(FULL_TOML))
        self.assertEqual(loaded.problems, ())
        assert loaded.config is not None
        config = loaded.config
        self.assertEqual(
            (config.server.host, config.server.port, config.server.rate_hz),
            ("0.0.0.0", 9091, 30.0),
        )
        self.assertEqual(config.server.action_timeout_s, 1.5)
        self.assertEqual(config.robot.backend, "fake")
        self.assertEqual(config.robot.ip, "10.0.0.1")
        self.assertFalse(config.robot.reset_on_start)
        self.assertEqual(config.robot.reset_relative_dynamics, 0.5)
        self.assertEqual(config.robot.payload_mass_kg, 0.5)
        self.assertEqual(config.robot.payload_com_m, (0.1, 0.2, 0.3))
        wrist = config.cameras["observation/wrist_image_left"]
        self.assertEqual((wrist.serial, wrist.width, wrist.height), (1, 640, 360))

    def test_missing_sections_use_the_hardware_defaults(self) -> None:
        config, problems = parse_station_config({})
        self.assertEqual(problems, [])
        self.assertEqual(config.server, ServerConfig())
        self.assertEqual(config.robot.backend, "franky")
        self.assertEqual(config.robot.payload_mass_kg, 1.1)
        self.assertEqual(config.robot.payload_com_m, (0.0, 0.0, 0.057))
        self.assertEqual(tuple(config.cameras), POLICY_CAMERA_KEYS)
        self.assertEqual({camera.backend for camera in config.cameras.values()}, {"zed"})
        self.assertEqual(config.gripper, GripperConfig())

    def test_missing_file_is_a_problem_value(self) -> None:
        loaded = load_config(self.directory / "absent.toml")
        self.assertIsNone(loaded.config)
        self.assertTrue(any("cannot read" in problem for problem in loaded.problems), loaded.problems)

    def test_malformed_toml_is_a_problem_value(self) -> None:
        loaded = load_config(self.write("[server\nport = 0"))
        self.assertIsNone(loaded.config)
        self.assertTrue(any("invalid TOML" in problem for problem in loaded.problems), loaded.problems)

    def test_undecodable_file_is_a_problem_value(self) -> None:
        path = self.directory / "bytes.toml"
        path.write_bytes(b"\xff\xfe[server]")
        loaded = load_config(path)
        self.assertIsNone(loaded.config)
        self.assertTrue(loaded.problems)

    def test_unknown_keys_are_reported(self) -> None:
        loaded = load_config(self.write("[server]\nport = 9090\nmystery = 1\n[robot]\nmystery = 2\n"))
        self.assertTrue(any("unknown key server.mystery" in problem for problem in loaded.problems))
        self.assertTrue(any("unknown key robot.mystery" in problem for problem in loaded.problems))

    def test_wrong_toml_types_are_reported(self) -> None:
        text = '[server]\nport = "9090"\nrate_hz = "fast"\n[robot]\nreset_on_start = 1\n'
        loaded = load_config(self.write(text))
        self.assertTrue(any("server.port must be an integer" in problem for problem in loaded.problems))
        self.assertTrue(any("server.rate_hz must be a finite number" in problem for problem in loaded.problems))
        self.assertTrue(any("robot.reset_on_start must be a boolean" in problem for problem in loaded.problems))

    def test_unknown_camera_key_is_reported(self) -> None:
        loaded = load_config(self.write('[cameras]\n"observation/nope" = { backend = "fake" }\n'))
        self.assertTrue(any("unknown camera key" in problem for problem in loaded.problems), loaded.problems)

    def test_empty_cameras_table_is_reported(self) -> None:
        loaded = load_config(self.write("[cameras]\n"))
        self.assertTrue(any("at least one camera" in problem for problem in loaded.problems), loaded.problems)

    def test_gripper_type_errors_are_reported(self) -> None:
        text = '[gripper]\nbackend = "robotiq"\ndevice_id = "9"\nspeed = "fast"\ncom_port = 5\n'
        loaded = load_config(self.write(text))
        for needle in ("gripper.device_id must be an integer", "gripper.speed must be an integer"):
            self.assertTrue(any(needle in problem for problem in loaded.problems), loaded.problems)
        port_problem = "gripper.com_port must be a string"
        self.assertTrue(any(port_problem in problem for problem in loaded.problems), loaded.problems)


class TestValidation(unittest.TestCase):
    def assert_problem(self, config: StationConfig, needle: str) -> None:
        problems = station_config_problems(config)
        self.assertTrue(any(needle in problem for problem in problems), problems)

    def test_default_config_is_valid(self) -> None:
        self.assertEqual(station_config_problems(StationConfig()), [])

    def test_server_values(self) -> None:
        base = station_config()
        for server, needle in (
            (replace(base.server, host=""), "server.host"),
            (replace(base.server, port=0), "server.port"),
            (replace(base.server, port=65536), "server.port"),
            (replace(base.server, rate_hz=0.0), "server.rate_hz"),
            (replace(base.server, rate_hz=float("inf")), "server.rate_hz"),
            (replace(base.server, action_timeout_s=-1.0), "server.action_timeout_s"),
        ):
            with self.subTest(needle=needle):
                self.assert_problem(replace(base, server=server), needle)

    def test_robot_values(self) -> None:
        base = station_config()
        for robot, needle in (
            (replace(base.robot, backend="nope"), "robot.backend"),
            (replace(base.robot, ip=""), "robot.ip"),
            (replace(base.robot, reset_on_start="yes"), "robot.reset_on_start"),  # type: ignore[arg-type]
            (replace(base.robot, reset_relative_dynamics=0.0), "robot.reset_relative_dynamics"),
            (replace(base.robot, reset_relative_dynamics=1.5), "robot.reset_relative_dynamics"),
            (replace(base.robot, payload_mass_kg=-1.0), "robot.payload_mass_kg"),
            (replace(base.robot, payload_com_m=(0.0, 0.0)), "robot.payload_com_m"),  # type: ignore[arg-type]
        ):
            with self.subTest(needle=needle):
                self.assert_problem(replace(base, robot=robot), needle)

    def test_camera_values(self) -> None:
        base = station_config()
        bad = CameraConfig(backend="fake")
        for cameras, needle in (
            ({}, "at least one camera"),
            ({POLICY_CAMERA_KEYS[0]: CameraConfig(backend="nope")}, "backend"),
            ({POLICY_CAMERA_KEYS[0]: replace(bad, serial=-1)}, "serial"),
            ({POLICY_CAMERA_KEYS[0]: replace(bad, width=0)}, "width"),
            ({POLICY_CAMERA_KEYS[0]: replace(bad, height=-2)}, "height"),
        ):
            with self.subTest(needle=needle):
                self.assert_problem(replace(base, cameras=cameras), needle)

    def test_one_camera_is_enough(self) -> None:
        config = replace(station_config(), cameras={POLICY_CAMERA_KEYS[0]: CameraConfig(backend="fake")})
        self.assertEqual(station_config_problems(config), [])

    def test_not_a_station_config_is_a_problem_value(self) -> None:
        self.assertEqual(station_config_problems({}), ["config must be a StationConfig"])  # type: ignore[arg-type]


class TestGripperConfig(unittest.TestCase):
    def assert_problem(self, config: StationConfig, needle: str) -> None:
        problems = station_config_problems(config)
        self.assertTrue(any(needle in problem for problem in problems), problems)

    def test_gripper_defaults_are_the_null_backend(self) -> None:
        config, problems = parse_station_config({})
        self.assertEqual(problems, [])
        self.assertEqual(config.gripper, GripperConfig())
        self.assertEqual((config.gripper.backend, config.gripper.device_id), ("null", 9))
        self.assertEqual((config.gripper.com_port, config.gripper.speed, config.gripper.force), (None, 150, 100))

    def test_robotiq_gripper_table_parses_and_validates(self) -> None:
        config, problems = parse_station_config(
            {
                "gripper": {
                    "backend": "robotiq",
                    "device_id": 12,
                    "com_port": "/dev/ttyUSB0",
                    "speed": 200,
                    "force": 50,
                }
            }
        )
        self.assertEqual(problems, [])
        self.assertEqual(
            config.gripper,
            GripperConfig(backend="robotiq", device_id=12, com_port="/dev/ttyUSB0", speed=200, force=50),
        )

    def test_unknown_gripper_key_is_reported(self) -> None:
        _, problems = parse_station_config({"gripper": {"mystery": 1}})
        self.assertTrue(any("unknown key gripper.mystery" in problem for problem in problems), problems)

    def test_bad_gripper_values_are_reported(self) -> None:
        base = station_config()
        for gripper, needle in (
            (replace(base.gripper, backend="nope"), "gripper.backend"),
            (replace(base.gripper, device_id=0), "gripper.device_id"),
            (replace(base.gripper, device_id=248), "gripper.device_id"),
            (replace(base.gripper, speed=-1), "gripper.speed"),
            (replace(base.gripper, speed=256), "gripper.speed"),
            (replace(base.gripper, force=-1), "gripper.force"),
            (replace(base.gripper, force=256), "gripper.force"),
            (replace(base.gripper, com_port=""), "gripper.com_port"),
            (replace(base.gripper, com_port=5), "gripper.com_port"),  # type: ignore[arg-type]
        ):
            with self.subTest(needle=needle):
                self.assert_problem(replace(base, gripper=gripper), needle)


class TestDefaultsHelpers(unittest.TestCase):
    def test_fake_cameras_helper_is_valid(self) -> None:
        config = replace(station_config(), cameras=fake_cameras(64, 48))
        self.assertEqual(station_config_problems(config), [])
        self.assertEqual(config.cameras[POLICY_CAMERA_KEYS[0]].width, 64)

    def test_robot_defaults_record_payload_provenance(self) -> None:
        robot = RobotConfig()
        self.assertEqual((robot.payload_mass_kg, robot.payload_com_m), (1.1, (0.0, 0.0, 0.057)))


class TestResetJoints(unittest.TestCase):
    def test_optional_position_mode_reset_pose_is_validated(self) -> None:
        good, problems = parse_station_config({"robot": {"reset_joints": list(droid.RESET_JOINTS)}})
        self.assertEqual(problems, [])
        self.assertEqual(tuple(good.robot.reset_joints), tuple(float(x) for x in droid.RESET_JOINTS))
        _, wrong_length = parse_station_config({"robot": {"reset_joints": [0.0] * 6}})
        _, out_of_limits = parse_station_config({"robot": {"reset_joints": [9.0] * 7}})
        self.assertTrue(any("reset_joints" in problem for problem in wrong_length))
        self.assertTrue(any("reset_joints" in problem for problem in out_of_limits))


if __name__ == "__main__":
    unittest.main()
