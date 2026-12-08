"""Station lifecycle operations: hold, park, camera pause/resume."""

from __future__ import annotations

import unittest

import numpy as np
from artoo import droid
from artoo.station import HardwareStation, StationSettings

from tests.doubles import local_ports


def station(settings: StationSettings | None = None) -> tuple[HardwareStation, object]:
    ports = local_ports()
    for camera in ports.cameras.values():
        camera.open()
    value = settings or StationSettings()
    return HardwareStation(ports.arm, ports.cameras, ports.gripper, value), ports


class TestHold(unittest.TestCase):
    def test_hold_starts_impedance_without_moving(self) -> None:
        hardware, ports = station()
        fault = hardware.hold()
        self.assertIsNone(fault)
        self.assertEqual(ports.arm.moves, [])
        self.assertTrue(ports.arm.impedance)
        self.assertEqual(ports.gripper.commands, [0.0])


class TestPark(unittest.TestCase):
    def test_park_uses_the_configured_park_pose(self) -> None:
        pose = (0.1, -0.6, 0.2, -2.1, 0.3, 1.7, 0.4)
        hardware, ports = station(StationSettings(park_joints=pose))
        self.assertIsNone(hardware.park())
        self.assertEqual(len(ports.arm.moves), 1)
        np.testing.assert_allclose(ports.arm.moves[0][0], np.asarray(pose))
        self.assertEqual(ports.gripper.commands, [0.0])

    def test_park_defaults_to_the_droid_reset_pose(self) -> None:
        hardware, ports = station()
        self.assertIsNone(hardware.park())
        np.testing.assert_allclose(ports.arm.moves[0][0], droid.RESET_JOINTS)


class TestCameraPause(unittest.TestCase):
    def test_pause_and_resume_touch_every_camera(self) -> None:
        hardware, ports = station()
        hardware.pause_cameras()
        self.assertTrue(all(camera.paused for camera in ports.cameras.values()))
        hardware.resume_cameras()
        self.assertFalse(any(camera.paused for camera in ports.cameras.values()))


if __name__ == "__main__":
    unittest.main()
