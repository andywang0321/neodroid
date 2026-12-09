"""The additive ``observation/joint_target``: last commanded target (T3).

The key is an additive manifest value (the API stays 1.0), so every station
declares it and its observation must carry it. The hardware station reports the
target it last sent (``_q_d``) and falls back to the measured q before the first
command; ``reset``/``hold``/``park`` seed ``_q_d`` so the value is always
finite and defined.
"""

from __future__ import annotations

import unittest

import numpy as np
from artoo import droid
from artoo.cli import station_settings
from artoo.manifest import build_station_manifest
from artoo.station import HardwareStation

from tests.doubles import LocalPorts, local_ports, station_config

KEY = "observation/joint_target"
ACTION = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def hardware_station() -> tuple[HardwareStation, LocalPorts]:
    ports = local_ports()
    for camera in ports.cameras.values():
        camera.open()
    config = station_config()
    return HardwareStation(ports.arm, ports.cameras, ports.gripper, station_settings(config)), ports


class TestHardwareManifestDeclaration(unittest.TestCase):
    def test_hardware_manifest_declares_seven_float32_values(self) -> None:
        spec = build_station_manifest(station_config()).observations[KEY]
        self.assertEqual((spec.shape, spec.dtype), ((7,), "float32"))


class TestObservationSuppliesTheTarget(unittest.TestCase):
    def test_after_reset_the_target_is_the_reset_pose(self) -> None:
        hardware, _ports = hardware_station()
        try:
            self.assertIsNone(hardware.reset())
            values = hardware.observe()
        finally:
            hardware.close()
        self.assertEqual(values[KEY], [float(value) for value in droid.RESET_JOINTS])

    def test_after_a_command_the_target_is_the_commanded_target(self) -> None:
        hardware, ports = hardware_station()
        try:
            self.assertIsNone(hardware.reset())
            self.assertIsNone(hardware.apply(ACTION))
            values = hardware.observe()
        finally:
            hardware.close()
        self.assertEqual(values[KEY], [float(value) for value in ports.arm.targets[-1]])

    def test_before_a_command_the_target_is_the_measured_q(self) -> None:
        hardware, ports = hardware_station()
        try:
            values = hardware.observe()
        finally:
            hardware.close()
        self.assertEqual(values[KEY], [float(value) for value in ports.arm.q])

    def test_hold_seeds_the_target_from_the_measured_q(self) -> None:
        hardware, ports = hardware_station()
        ports.arm.q = np.full(droid.DOF, 0.1)
        try:
            self.assertIsNone(hardware.hold())
            values = hardware.observe()
        finally:
            hardware.close()
        self.assertEqual(values[KEY], [0.1] * droid.DOF)

    def test_park_seeds_the_target_from_the_motion_target(self) -> None:
        hardware, ports = hardware_station()
        try:
            self.assertIsNone(hardware.park())
            values = hardware.observe()
        finally:
            hardware.close()
        self.assertEqual(values[KEY], [float(value) for value in droid.RESET_JOINTS])
