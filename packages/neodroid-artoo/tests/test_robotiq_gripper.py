"""The Robotiq 2F-85 backend behind the frozen ``GripperPort``, with a fake SDK.

``pyrobotiqgripper`` is never imported for real: each test injects a fake module
through ``sys.modules``, so the suite stays offline and deterministic.
"""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

from artoo.hardware.contract import HardwareFault
from artoo.hardware.robotiq_gripper import RobotiqGripper, bits_from_position, position_from_bits

MODULE = "pyrobotiqgripper"


class FakeDriver:
    """A fake ``pyrobotiqgripper.RobotiqGripper`` that records its calls."""

    instances: list[FakeDriver] = []

    def __init__(self, device_id: int = 9, com_port: str | None = None) -> None:
        self.device_id = device_id
        self.com_port = com_port
        self.bits: int | None = 0
        self.calls: list[str] = []
        self.moves: list[dict[str, Any]] = []
        self.refresh_reads: list[bool] = []
        self.connect_error: Exception | None = None
        self.activate_error: Exception | None = None
        self.position_error: Exception | None = None
        self.move_error: Exception | None = None
        self.disconnect_error: Exception | None = None
        FakeDriver.instances.append(self)

    def connect(self) -> None:
        self.calls.append("connect")
        if self.connect_error is not None:
            raise self.connect_error

    def activate(self) -> None:
        self.calls.append("activate")
        if self.activate_error is not None:
            raise self.activate_error

    def position(self, refreshStatus: bool = False) -> int | None:
        self.refresh_reads.append(refreshStatus)
        if self.position_error is not None:
            raise self.position_error
        return self.bits

    def move(self, position: int, speed: int = 255, force: int = 255, wait: bool = True) -> None:
        self.calls.append("move")
        if self.move_error is not None:
            raise self.move_error
        self.moves.append({"position": position, "speed": speed, "force": force, "wait": wait})
        self.bits = position

    def disconnect(self) -> None:
        self.calls.append("disconnect")
        if self.disconnect_error is not None:
            raise self.disconnect_error


class FailingDriver(FakeDriver):
    """A driver whose setup fails after construction."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.connect_error = RuntimeError("no serial port")


def module_with(driver: type[FakeDriver]) -> SimpleNamespace:
    return SimpleNamespace(RobotiqGripper=driver)


def assert_fault(test: unittest.TestCase, fault: object, kind: str) -> HardwareFault:
    test.assertIsInstance(fault, HardwareFault)
    assert isinstance(fault, HardwareFault)
    test.assertEqual(fault.kind, kind)
    return fault


class FakeSdkCase(unittest.TestCase):
    """Inject a fake ``pyrobotiqgripper`` module and connect one gripper."""

    driver_class: type[FakeDriver] = FakeDriver

    def setUp(self) -> None:
        FakeDriver.instances.clear()
        patcher = mock.patch.dict(sys.modules, {MODULE: module_with(self.driver_class)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.gripper = RobotiqGripper(device_id=9, com_port="/dev/ttyUSB0", speed=150, force=100)
        self.assertIsNone(self.gripper.connect())
        self.driver = FakeDriver.instances[-1]


class TestLazyImport(unittest.TestCase):
    def test_constructor_does_not_import_the_sdk(self) -> None:
        with mock.patch.dict(sys.modules, {MODULE: None}):
            gripper = RobotiqGripper()
        self.assertIsInstance(gripper, RobotiqGripper)

    def test_missing_sdk_is_a_connection_fault_not_an_exception(self) -> None:
        with mock.patch.dict(sys.modules, {MODULE: None}):
            fault = RobotiqGripper().connect()
        message = assert_fault(self, fault, "connection").message
        self.assertIn("pyrobotiqgripper", message)


class TestConnect(FakeSdkCase):
    def test_connect_then_activate_with_documented_settings(self) -> None:
        self.assertEqual(self.driver.calls, ["connect", "activate"])
        self.assertEqual((self.driver.device_id, self.driver.com_port), (9, "/dev/ttyUSB0"))

    def test_auto_detected_com_port_and_device_id_are_forwarded(self) -> None:
        gripper = RobotiqGripper(device_id=12)
        self.assertIsNone(gripper.connect())
        self.assertEqual((FakeDriver.instances[-1].device_id, FakeDriver.instances[-1].com_port), (12, None))

    def test_connect_is_idempotent(self) -> None:
        self.assertIsNone(self.gripper.connect())
        self.assertEqual(self.driver.calls, ["connect", "activate"])

    def test_a_failing_connection_is_a_connection_fault(self) -> None:
        self._inject(FailingDriver)
        fault = RobotiqGripper().connect()
        self.assertIn("no serial port", assert_fault(self, fault, "connection").message)

    def test_a_failing_activate_is_a_connection_fault(self) -> None:
        class ActivateFails(FakeDriver):
            def activate(self) -> None:
                raise RuntimeError("activation timed out")

        self._inject(ActivateFails)
        assert_fault(self, RobotiqGripper().connect(), "connection")

    def _inject(self, driver: type[FakeDriver]) -> None:
        patcher = mock.patch.dict(sys.modules, {MODULE: module_with(driver)})
        patcher.start()
        self.addCleanup(patcher.stop)


class TestRead(FakeSdkCase):
    def test_bit_readings_map_to_normalized_positions(self) -> None:
        for bits, expected in ((0, 0.0), (255, 1.0), (128, 128 / 255)):
            with self.subTest(bits=bits):
                self.driver.bits = bits
                self.assertAlmostEqual(self.gripper.read(), expected)

    def test_read_fresh_requests_a_modbus_refresh(self) -> None:
        self.driver.bits = 255
        self.assertAlmostEqual(self.gripper.read_fresh(), 1.0)
        self.assertEqual(self.driver.refresh_reads[-1], True)
        self.assertAlmostEqual(self.gripper.read(), 1.0)
        self.assertEqual(self.driver.refresh_reads[-1], False)

    def test_none_position_falls_back_to_the_last_command(self) -> None:
        self.assertIsNone(self.gripper.command(0.5))
        self.driver.bits = None
        self.assertAlmostEqual(self.gripper.read(), 0.5, places=2)

    def test_none_position_without_a_command_returns_open(self) -> None:
        self.driver.bits = None
        self.assertEqual(self.gripper.read(), 0.0)

    def test_read_before_connect_is_a_connection_fault(self) -> None:
        assert_fault(self, RobotiqGripper().read(), "connection")

    def test_a_driver_read_exception_is_a_command_fault(self) -> None:
        self.driver.position_error = RuntimeError("modbus timeout")
        self.assertIn("modbus timeout", assert_fault(self, self.gripper.read(), "command").message)


class TestCommand(FakeSdkCase):
    def test_normalized_positions_map_to_robotiq_bits(self) -> None:
        for position, bits in ((0.0, 0), (1.0, 255), (0.5, 128)):
            with self.subTest(position=position):
                self.assertIsNone(self.gripper.command(position))
                self.assertEqual(self.driver.moves[-1]["position"], bits)

    def test_out_of_range_commands_are_clamped(self) -> None:
        for position, bits in ((-2.0, 0), (2.0, 255)):
            with self.subTest(position=position):
                self.assertIsNone(self.gripper.command(position))
                self.assertEqual(self.driver.moves[-1]["position"], bits)

    def test_configured_speed_force_and_non_blocking_move(self) -> None:
        self.assertIsNone(self.gripper.command(0.0))
        self.assertEqual(self.driver.moves[-1], {"position": 0, "speed": 150, "force": 100, "wait": False})

    def test_non_finite_command_is_rejected_before_the_driver(self) -> None:
        assert_fault(self, self.gripper.command(float("nan")), "command")
        self.assertEqual(self.driver.moves, [])

    def test_command_before_connect_is_a_connection_fault(self) -> None:
        assert_fault(self, RobotiqGripper().command(0.0), "connection")

    def test_a_driver_command_exception_is_a_command_fault(self) -> None:
        self.driver.move_error = RuntimeError("register timeout")
        assert_fault(self, self.gripper.command(1.0), "command")


class TestClose(FakeSdkCase):
    def test_close_disconnects_once(self) -> None:
        self.gripper.close()
        self.assertEqual(self.driver.calls.count("disconnect"), 1)

    def test_close_is_idempotent(self) -> None:
        self.gripper.close()
        self.gripper.close()
        self.assertEqual(self.driver.calls.count("disconnect"), 1)

    def test_close_survives_a_driver_disconnect_exception(self) -> None:
        self.driver.disconnect_error = RuntimeError("already disconnected")
        self.gripper.close()
        self.gripper.close()

    def test_read_after_close_is_a_connection_fault(self) -> None:
        self.gripper.close()
        assert_fault(self, self.gripper.read(), "connection")


class TestPositionConversions(unittest.TestCase):
    def test_bits_from_position_clamps_and_rounds(self) -> None:
        for position, bits in ((0.0, 0), (0.25, 64), (1.0, 255), (-1.0, 0), (2.0, 255)):
            with self.subTest(position=position):
                self.assertEqual(bits_from_position(position), bits)

    def test_position_from_bits_clamps_and_normalizes(self) -> None:
        for bits, position in ((0, 0.0), (255, 1.0), (128, 128 / 255), (-9, 0.0), (300, 1.0)):
            with self.subTest(bits=bits):
                self.assertAlmostEqual(position_from_bits(bits), position)


if __name__ == "__main__":
    unittest.main()
