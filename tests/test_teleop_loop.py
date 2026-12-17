"""Loop, station-preparation and CLI tests for examples/teleop.py.

Uses the fake Robot/device/keyboard/clock from tests/teleop_support.py; no
SpaceMouse, terminal or station is touched.
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import time
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest import mock

from threepio import Disconnected, StationError

from tests.teleop_support import (
    FakeClock,
    FakeMouseDevice,
    FakeRobot,
    ScriptedDevice,
    ScriptedKeys,
    load_teleop,
)

teleop = load_teleop()
core = teleop.core


class TestLoop(unittest.TestCase):
    def test_keys_buttons_and_steps_end_to_end(self) -> None:
        robot = FakeRobot()
        states = [
            core.DeviceState(),
            core.DeviceState(x=0.6, yaw=0.03),
            core.DeviceState(x=0.6, yaw=0.03, buttons=(1, 0)),
            core.DeviceState(buttons=(1, 0)),
        ]
        clock, lines = FakeClock(), []
        code = teleop.run_loop(
            robot,
            ScriptedDevice(states),
            core.Options(dataset="pick-block", task="pick up the block"),
            read_keys=ScriptedKeys([" ", "", "", "s", "q"]).read,
            pacer=core.Pacer(15.0, client_paced=True, clock=clock, sleep=clock.sleep),
            max_ticks=10,
            out=lines.append,
        )
        self.assertEqual(code, 0)
        self.assertTrue(robot.closed)
        self.assertEqual([mode for _action, mode in robot.steps], ["cartesian_velocity"] * 4)
        self.assertEqual(robot.steps[0][0], [0.0] * 7)
        self.assertEqual(robot.steps[1][0], [0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(robot.steps[2][0], [0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual(robot.steps[3][0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertIn("[episode 0] started (dataset pick-block, v3.0)", lines)
        self.assertIn("[episode 0] stopped success, 3 frames", lines)
        self.assertIn("[gripper] closed", lines)
        self.assertIn("[exit] quit requested", lines)
        self.assertEqual(len(clock.sleeps), 4)

    def test_no_steps_until_space_resets(self) -> None:
        robot = FakeRobot()
        states = [core.DeviceState(x=0.5), core.DeviceState(x=0.5), core.DeviceState(x=0.5)]
        lines: list[str] = []
        code = teleop.run_loop(
            robot,
            ScriptedDevice(states),
            core.Options(),
            read_keys=ScriptedKeys(["", "", " ", "q"]).read,
            pacer=core.Pacer(15.0, client_paced=False),
            max_ticks=10,
            out=lines.append,
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(robot.steps), 1)  # only after the reset, not on the two ticks before it
        self.assertEqual(robot.calls[0], ("reset",))
        self.assertEqual(lines.count("[waiting] press space to reset the arm and start"), 1)

    def test_ctrl_c_discards_and_exits_zero(self) -> None:
        robot = FakeRobot()
        reads = iter([" "])

        def read_keys() -> str:
            try:
                return next(reads)
            except StopIteration:
                raise KeyboardInterrupt from None

        code = teleop.run_loop(
            robot,
            ScriptedDevice([core.DeviceState()]),
            core.Options(dataset="d", task="t"),
            read_keys=read_keys,
            pacer=core.Pacer(15.0, client_paced=False),
            out=lambda _line: None,
        )
        self.assertEqual(code, 0)
        self.assertTrue(robot.closed)
        self.assertEqual(robot.handles[0].outcomes, [])
        self.assertFalse(robot.handles[0].active)

    def test_spacemouse_error_discards_and_exits_one(self) -> None:
        robot = FakeRobot()
        device = ScriptedDevice([core.DeviceState()])
        device.error = RuntimeError("unplugged")
        lines: list[str] = []
        code = teleop.run_loop(
            robot,
            device,
            core.Options(dataset="d", task="t"),
            read_keys=ScriptedKeys([" "]).read,
            pacer=core.Pacer(15.0, client_paced=False),
            out=lines.append,
        )
        self.assertEqual(code, 1)
        self.assertTrue(robot.closed)
        self.assertEqual(robot.handles[0].outcomes, [])
        self.assertTrue(any("SpaceMouse read failed" in line for line in lines))

    def test_fatal_station_error_discards_and_exits_one(self) -> None:
        robot = FakeRobot()
        robot.step_error = Disconnected("station went away")
        lines: list[str] = []
        code = teleop.run_loop(
            robot,
            ScriptedDevice([core.DeviceState()]),
            core.Options(dataset="d", task="t"),
            read_keys=ScriptedKeys([" "]).read,
            pacer=core.Pacer(15.0, client_paced=False),
            out=lines.append,
        )
        self.assertEqual(code, 1)
        self.assertTrue(robot.closed)
        self.assertFalse(robot.handles[0].active)
        self.assertTrue(any("session failed" in line for line in lines))


class TestFaultRecovery(unittest.TestCase):
    def test_hardware_fault_retries_the_warm_with_a_reset(self) -> None:
        robot = mock.Mock()
        robot.wait_ready.side_effect = StationError("hardware_fault", "camera open failed")
        lines: list[str] = []
        teleop.wait_for_ready(robot, say=lines.append)
        robot.reset.assert_called_once_with()
        self.assertTrue(any("retrying the warm-up" in line for line in lines))

    def test_other_errors_are_not_retried(self) -> None:
        robot = mock.Mock()
        robot.wait_ready.side_effect = StationError("startup_timeout", "slow")
        with self.assertRaises(StationError):
            teleop.wait_for_ready(robot, say=lambda _line: None)
        robot.reset.assert_not_called()

    def test_a_ready_station_is_not_reset(self) -> None:
        robot = mock.Mock()
        teleop.wait_for_ready(robot, say=lambda _line: None)
        robot.reset.assert_not_called()


class TestPrepare(unittest.TestCase):
    def test_returns_the_cadence_of_a_capable_station(self) -> None:
        self.assertEqual(teleop.prepare(FakeRobot(cadence="clock"), core.Options()), "clock")

    def test_rejects_a_station_without_cartesian_velocity(self) -> None:
        robot = FakeRobot(modes=("joint_velocity",))
        with self.assertRaises(teleop.UsageError):
            teleop.prepare(robot, core.Options())

    def test_dataset_needs_a_station_with_recording(self) -> None:
        robot = FakeRobot(formats=())
        with self.assertRaises(teleop.UsageError):
            teleop.prepare(robot, core.Options(dataset="pick-block", task="pick up the block"))
        self.assertEqual(teleop.prepare(robot, core.Options()), "client")

    def test_format_must_be_advertised(self) -> None:
        robot = FakeRobot(formats=("v2.1",))
        with self.assertRaises(teleop.UsageError):
            teleop.prepare(robot, core.Options(dataset="pick-block", task="pick up the block", format="v3.0"))


class TestCommandLine(unittest.TestCase):
    def assert_parse_error(self, argv: list[str]) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            teleop.parse_args(argv)

    def test_defaults(self) -> None:
        options = teleop.parse_args([])
        self.assertEqual((options.host, options.port, options.rate), ("10.42.0.1", 9090, 15.0))
        self.assertEqual((options.dataset, options.task, options.format), (None, None, "v3.0"))
        self.assertEqual((options.deadband, options.invert, options.gripper_toggle), (0.05, frozenset(), True))

    def test_recording_flags_device_and_invert(self) -> None:
        record_args = ["--dataset", "pick-block", "--task", "pick", "--format", "v2.1"]
        extra_args = ["--invert", "x,rz", "--no-gripper-toggle", "--device", "SpaceNavigator", "--device-index", "1"]
        options = teleop.parse_args(record_args + extra_args)
        self.assertEqual((options.dataset, options.task, options.format), ("pick-block", "pick", "v2.1"))
        self.assertEqual(options.invert, frozenset({"x", "rz"}))
        self.assertFalse(options.gripper_toggle)
        self.assertEqual((options.device, options.device_index), ("SpaceNavigator", 1))

    def test_dataset_requires_task(self) -> None:
        self.assert_parse_error(["--dataset", "pick-block"])

    def test_unknown_invert_axis_is_rejected(self) -> None:
        self.assert_parse_error(["--invert", "up"])

    def test_bad_rate_and_deadband_are_rejected(self) -> None:
        self.assert_parse_error(["--rate", "0"])
        self.assert_parse_error(["--deadband", "1.0"])

    def test_tuning_and_convention_flags(self) -> None:
        options = teleop.parse_args(["--axis-convention", "hid_z_up", "--tune-port", "8765", "--tuning", "/tmp/t.json"])
        self.assertEqual(
            (options.axis_convention, options.tune_port, options.tuning), ("hid_z_up", 8765, "/tmp/t.json")
        )
        defaults = teleop.parse_args([])
        self.assertEqual((defaults.axis_convention, defaults.tune_port, defaults.tuning), ("ros", 0, None))
        self.assert_parse_error(["--axis-convention", "nope"])
        self.assert_parse_error(["--tune-port", "70000"])

    def test_banner_names_cadence_and_target(self) -> None:
        recording = teleop.banner(core.Options(dataset="pick-block", task="pick", format="v3.0"), "client")
        self.assertIn("cadence client", recording)
        self.assertIn("dataset 'pick-block'", recording)
        self.assertIn("teleop only", teleop.banner(core.Options(), "clock"))


class TestSpaceMouseReader(unittest.TestCase):
    def test_polls_in_the_background_and_closes_the_device(self) -> None:
        state = SimpleNamespace(x=0.75, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0, buttons=[1, 0])
        device = FakeMouseDevice(state)
        reader = teleop.SpaceMouseReader(device, poll_interval_s=0.001).start()
        self.addCleanup(reader.close)
        deadline = time.monotonic() + 2.0
        while reader.latest().x != 0.75 and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertEqual(reader.latest().x, 0.75)
        self.assertEqual(reader.latest().buttons, (1, 0))
        self.assertIsNone(reader.error)
        reader.close()
        self.assertTrue(device.closed)

    def test_a_read_error_is_published(self) -> None:
        device = FakeMouseDevice(error=RuntimeError("unplugged"))
        reader = teleop.SpaceMouseReader(device, poll_interval_s=0.001).start()
        self.addCleanup(reader.close)
        deadline = time.monotonic() + 2.0
        while reader.error is None and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertIsInstance(reader.error, RuntimeError)
        self.assertEqual(reader.latest().x, 0.0)


class TestDeviceOpening(unittest.TestCase):
    def test_a_missing_pyspacemouse_gets_the_install_hint(self) -> None:
        with mock.patch.dict(sys.modules, {"pyspacemouse": None}), self.assertRaises(teleop.UsageError) as caught:
            teleop.open_device()
        self.assertIn("uv pip install", str(caught.exception))

    def test_device_selection_is_passed_to_pyspacemouse_open(self) -> None:
        calls: list[dict[str, Any]] = []

        def fake_open(**kwargs: Any) -> str:
            calls.append(kwargs)
            return "the-device"

        with mock.patch.dict(sys.modules, {"pyspacemouse": SimpleNamespace(open=fake_open)}):
            self.assertEqual(teleop.open_device("SpaceNavigator", 2), "the-device")
        self.assertEqual(calls, [{"device": "SpaceNavigator", "device_index": 2}])

    def test_pick_device_path_finds_the_six_axis_descriptor(self) -> None:
        descriptors = {"/dev/hidraw1": b"\x06\x0a\xff", "/dev/hidraw6": b"\x06\x00\xff\x05\x01\x09\x08"}
        self.assertEqual(teleop.pick_device_path(list(descriptors), descriptors.__getitem__), "/dev/hidraw6")

    def test_pick_device_path_ignores_missing_descriptors(self) -> None:
        def missing(_path: str) -> bytes:
            raise OSError("no descriptor")

        self.assertIsNone(teleop.pick_device_path(["/dev/hidraw1"], missing))

    def test_auto_open_uses_the_six_axis_path_when_found(self) -> None:
        calls: list[str] = []
        connected = {"/dev/hidraw1": "UniversalReceiver", "/dev/hidraw6": "UniversalReceiver"}
        fake = SimpleNamespace(
            get_connected_devices_by_path=lambda: connected,
            open_by_path=lambda path, **kwargs: calls.append(path) or "six-axis-device",
        )
        with (
            mock.patch.dict(sys.modules, {"pyspacemouse": fake}),
            mock.patch.object(teleop, "pick_device_path", return_value="/dev/hidraw6"),
        ):
            self.assertEqual(teleop.open_device(), "six-axis-device")
        self.assertEqual(calls, ["/dev/hidraw6"])

    def test_auto_open_falls_back_to_the_default_device(self) -> None:
        calls: list[dict[str, Any]] = []
        fake = SimpleNamespace(
            get_connected_devices_by_path=lambda: {"/dev/hidraw1": "UniversalReceiver"},
            open=lambda **kwargs: calls.append(kwargs) or "default-device",
        )
        with (
            mock.patch.dict(sys.modules, {"pyspacemouse": fake}),
            mock.patch.object(teleop, "pick_device_path", return_value=None),
        ):
            self.assertEqual(teleop.open_device(), "default-device")
        self.assertEqual(calls, [{}])

    def test_universal_receiver_button_map_becomes_the_two_bit_map(self) -> None:
        @dataclass
        class Spec:
            channel: int
            byte: int
            bit: int

        @dataclass
        class Info:
            name: str
            button_specs: tuple
            button_names: tuple

        info = Info("UniversalReceiver", tuple(Spec(3, 1, i % 8) for i in range(15)), ("B",) * 15)
        device = SimpleNamespace(_info=info)
        teleop._fix_receiver_buttons(device)
        specs = [(spec.channel, spec.byte, spec.bit) for spec in device._info.button_specs]
        self.assertEqual(specs, [(3, 1, 0), (3, 1, 1)])
        self.assertEqual(device._info.button_names, ("LEFT", "RIGHT"))

    def test_other_devices_keep_their_button_map(self) -> None:
        info = SimpleNamespace(name="SpaceNavigator", button_specs=(1,), button_names=("B",))
        device = SimpleNamespace(_info=info)
        self.assertIs(teleop._fix_receiver_buttons(device)._info, info)

    def test_axis_convention_is_passed_to_open(self) -> None:
        calls: list[dict[str, Any]] = []

        def fake_open(**kwargs: Any) -> str:
            calls.append(kwargs)
            return "the-device"

        fake = SimpleNamespace(open=fake_open, AxisConvention=lambda value: ("axis", value))
        with mock.patch.dict(sys.modules, {"pyspacemouse": fake}):
            teleop.open_device("SpaceNavigator", 2, "ros")
        self.assertEqual(calls, [{"device": "SpaceNavigator", "device_index": 2, "axis_convention": ("axis", "ros")}])

    def test_key_reader_requires_a_terminal(self) -> None:
        with tempfile.TemporaryFile() as stream, self.assertRaises(teleop.UsageError):
            teleop.KeyReader(stream).__enter__()


if __name__ == "__main__":
    unittest.main()
