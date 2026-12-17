"""``HardwareStation.record_images``: record-resolution RGB8 frames per camera key.

``images`` (the policy stream) stays at the configured width/height; the
recorder reads ``record_images``, which calls ``CameraPort.read_full`` and
validates frames exactly like ``images`` does.
"""

from __future__ import annotations

import unittest

import numpy as np
from artoo.cameras.fake import FakeCamera
from artoo.cli import station_settings
from artoo.config import POLICY_CAMERA_KEYS, CameraConfig
from artoo.hardware.contract import CameraFrame, HardwareFault
from artoo.station import HardwareStation

from tests.doubles import LocalArm, LocalCamera, LocalGripper, station_config

WIDTH, HEIGHT = 80, 60
RECORD_WIDTH, RECORD_HEIGHT = 640, 360


def camera_config(record_width: int = RECORD_WIDTH, record_height: int = RECORD_HEIGHT) -> dict[str, CameraConfig]:
    return {
        key: CameraConfig(
            backend="fake", width=WIDTH, height=HEIGHT, record_width=record_width, record_height=record_height
        )
        for key in POLICY_CAMERA_KEYS
    }


class RecordCamera(LocalCamera):
    """A ``LocalCamera`` whose ``read_full`` is scripted and counted."""

    def __init__(
        self,
        shape: tuple[int, ...] = (RECORD_HEIGHT, RECORD_WIDTH, 3),
        dtype: object = np.uint8,
        fault: HardwareFault | None = None,
    ) -> None:
        super().__init__(width=WIDTH, height=HEIGHT)
        self.full_shape = shape
        self.full_dtype = dtype
        self.full_fault = fault
        self.full_reads = 0

    def read_full(self) -> CameraFrame | HardwareFault:
        self.full_reads += 1
        if not self.opened:
            return HardwareFault("camera", "camera is not open")
        if self.full_fault is not None:
            return self.full_fault
        return CameraFrame(
            rgb=np.full(self.full_shape, self.full_reads, dtype=self.full_dtype), t_capture_ns=self.full_reads
        )


def record_station(
    cameras: dict[str, LocalCamera], record_width: int = RECORD_WIDTH, record_height: int = RECORD_HEIGHT
) -> HardwareStation:
    config = station_config(cameras=camera_config(record_width, record_height))
    return HardwareStation(LocalArm(), cameras, LocalGripper(), station_settings(config))


def open_cameras(cameras: dict[str, LocalCamera]) -> None:
    for camera in cameras.values():
        assert camera.open() is None


class TestRecordImages(unittest.TestCase):
    def test_fake_cameras_serve_record_resolution_frames_for_every_key(self) -> None:
        cameras = {
            key: FakeCamera(WIDTH, HEIGHT, record_width=RECORD_WIDTH, record_height=RECORD_HEIGHT)
            for key in POLICY_CAMERA_KEYS
        }
        open_cameras(cameras)
        hardware = record_station(cameras)
        try:
            images = hardware.images()
            self.assertEqual(
                {key: image.shape for key, image in images.items()},
                {key: (HEIGHT, WIDTH, 3) for key in POLICY_CAMERA_KEYS},
            )
            full = hardware.record_images()
            self.assertIsInstance(full, dict)
            self.assertEqual(set(full), set(POLICY_CAMERA_KEYS))
            for frame in full.values():
                self.assertEqual(frame.shape, (RECORD_HEIGHT, RECORD_WIDTH, 3))
                self.assertEqual(frame.dtype, np.uint8)
            again = hardware.record_images()
            self.assertNotEqual(full[POLICY_CAMERA_KEYS[0]].tobytes(), again[POLICY_CAMERA_KEYS[0]].tobytes())
        finally:
            hardware.close()

    def test_record_images_reads_the_full_resolution_path_and_images_the_stream(self) -> None:
        cameras = {key: RecordCamera() for key in POLICY_CAMERA_KEYS}
        open_cameras(cameras)
        hardware = record_station(cameras)
        try:
            full = hardware.record_images()
            for key, camera in cameras.items():
                self.assertEqual(full[key].shape, (RECORD_HEIGHT, RECORD_WIDTH, 3))
                self.assertEqual(camera.full_reads, 1)
                self.assertEqual(camera.reads, 0)
            self.assertIsInstance(hardware.images(), dict)
            for camera in cameras.values():
                self.assertEqual(camera.full_reads, 1)
                self.assertEqual(camera.reads, 1)
        finally:
            hardware.close()

    def test_a_frame_with_the_wrong_shape_or_dtype_is_a_camera_fault(self) -> None:
        bad_frames = (
            RecordCamera(shape=(RECORD_HEIGHT, RECORD_WIDTH - 10, 3)),
            RecordCamera(shape=(RECORD_HEIGHT, RECORD_WIDTH)),
            RecordCamera(dtype=np.uint16),
            RecordCamera(shape=(RECORD_HEIGHT, RECORD_WIDTH, 4)),
        )
        for bad in bad_frames:
            cameras = {key: bad for key in POLICY_CAMERA_KEYS}
            bad.open()
            hardware = record_station(cameras)
            try:
                fault = hardware.record_images()
                self.assertIsInstance(fault, HardwareFault)
                self.assertEqual(fault.kind, "camera")
                self.assertIn("camera", fault.message)
            finally:
                hardware.close()

    def test_a_read_full_fault_is_returned_as_is(self) -> None:
        fault = HardwareFault("camera", "no frame from the sensor")
        cameras = {key: RecordCamera(fault=fault) for key in POLICY_CAMERA_KEYS}
        open_cameras(cameras)
        hardware = record_station(cameras)
        try:
            self.assertIs(hardware.record_images(), fault)
        finally:
            hardware.close()

    def test_record_images_before_camera_open_is_a_camera_fault(self) -> None:
        cameras = {
            key: FakeCamera(WIDTH, HEIGHT, record_width=RECORD_WIDTH, record_height=RECORD_HEIGHT)
            for key in POLICY_CAMERA_KEYS
        }
        hardware = record_station(cameras)
        try:
            fault = hardware.record_images()
            self.assertIsInstance(fault, HardwareFault)
            self.assertEqual(fault.kind, "camera")
        finally:
            hardware.close()

    def test_station_settings_carries_the_record_sizes_from_the_camera_config(self) -> None:
        settings = station_settings(station_config(cameras=camera_config(320, 180)))
        self.assertEqual(dict(settings.record_sizes), {key: (320, 180) for key in POLICY_CAMERA_KEYS})
        self.assertEqual(dict(settings.camera_sizes), {key: (WIDTH, HEIGHT) for key in POLICY_CAMERA_KEYS})


if __name__ == "__main__":
    unittest.main()
