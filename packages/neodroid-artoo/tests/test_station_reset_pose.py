"""The station reset pose is configurable (M2 A/B start-pose alignment)."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np
from artoo import droid
from artoo.cli import station_settings
from artoo.station import HardwareStation

from tests.doubles import local_ports, station_config


class TestConfiguredResetPose(unittest.TestCase):
    def test_reset_uses_the_position_mode_pose(self) -> None:
        ports = local_ports()
        target = np.array(droid.RESET_JOINTS, dtype=np.float64)
        target[0] += 0.1
        station = HardwareStation(
            ports.arm,
            ports.cameras,
            ports.gripper,
            replace(station_settings(station_config()), reset_joints=tuple(float(x) for x in target)),
        )
        try:
            self.assertIsNone(station.reset())
        finally:
            station.close()
        self.assertTrue(np.allclose(ports.arm.moves[-1][0], target))


if __name__ == "__main__":
    unittest.main()
