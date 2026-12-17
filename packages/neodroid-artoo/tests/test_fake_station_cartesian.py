"""The dev fake station steps both action modes through the real station.

``build_ports`` on the fake backends yields a ``FakeArm`` with a constant 6x7
Jacobian, fake cameras at 320x180/1280x720 and a null gripper, so the full
hardware station (both modes, canonical action, record frames) runs on a dev box.
"""

from __future__ import annotations

import unittest

import numpy as np
from artoo.cli import station_settings
from artoo.factory import build_ports, close_ports, connect_ports
from artoo.station import HardwareStation

from tests.doubles import fake_cameras, station_config


class TestFakeStationCartesian(unittest.TestCase):
    def setUp(self) -> None:
        config = station_config(cameras=fake_cameras())
        built = build_ports(config)
        self.assertEqual(built.problems, ())
        assert built.ports is not None
        self.ports = built.ports
        self.assertEqual(connect_ports(self.ports), [])
        self.hardware = HardwareStation(
            self.ports.arm, self.ports.cameras, self.ports.gripper, station_settings(config)
        )
        self.addCleanup(self._close)

    def _close(self) -> None:
        self.hardware.close()
        close_ports(self.ports)

    def test_the_fake_backends_step_both_action_modes(self) -> None:
        self.assertIsNone(self.hardware.reset())
        self.assertIsNone(self.hardware.apply([0.0] * 8, "joint_velocity"))
        joint_canonical = self.hardware.last_canonical_action()
        assert joint_canonical is not None
        self.assertEqual(len(joint_canonical), 8)
        self.assertIsNone(self.hardware.apply([0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25], "cartesian_velocity"))
        self.assertEqual(self.hardware.last_warnings(), ())
        canonical = self.hardware.last_canonical_action()
        assert canonical is not None
        self.assertEqual(len(canonical), 8)
        self.assertAlmostEqual(canonical[7], 0.25)
        self.assertTrue(np.all(np.abs(canonical[:7]) <= 1.0))
        self.assertTrue(np.any(np.abs(canonical[:7]) > 0.0))

    def test_the_fake_station_records_full_resolution_frames(self) -> None:
        self.assertIsNone(self.hardware.reset())
        record = self.hardware.record_images()
        self.assertIsInstance(record, dict)
        self.assertEqual({key: frame.shape for key, frame in record.items()}, {key: (720, 1280, 3) for key in record})
        images = self.hardware.images()
        self.assertEqual({key: frame.shape for key, frame in images.items()}, {key: (180, 320, 3) for key in record})


if __name__ == "__main__":
    unittest.main()
