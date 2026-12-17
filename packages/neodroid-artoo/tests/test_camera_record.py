"""The cameras' record-resolution path: ``read_full`` for the fake and ZED ports.

The policy stream (``read``) stays at 320x180; the recorder gets the native
HD720 RGB frame (or the fake pattern at ``record_width``/``record_height``).
"""

from __future__ import annotations

import time
import unittest

import numpy as np
from artoo.cameras.fake import FRAME_PERIOD_NS, FakeCamera
from artoo.cameras.zed import ZedCamera
from artoo.hardware.contract import CameraFrame, HardwareFault

from tests.test_cameras import _ZedTestCase


class TestFakeCameraRecord(unittest.TestCase):
    def test_record_dimensions_default_to_1280_by_720_and_are_configurable(self) -> None:
        default = FakeCamera()
        self.assertEqual((default.record_width, default.record_height), (1280, 720))
        camera = FakeCamera(64, 48, record_width=128, record_height=72)
        self.assertEqual((camera.width, camera.height), (64, 48))
        self.assertEqual((camera.record_width, camera.record_height), (128, 72))

    def test_read_full_uses_the_record_size_and_the_same_deterministic_pattern(self) -> None:
        camera = FakeCamera(64, 48, record_width=128, record_height=72)
        same_pattern = FakeCamera(128, 72)
        camera.open()
        same_pattern.open()
        frame = camera.read_full()
        self.assertIsInstance(frame, CameraFrame)
        self.assertEqual(frame.rgb.shape, (72, 128, 3))
        self.assertEqual(frame.rgb.dtype, np.uint8)
        np.testing.assert_array_equal(frame.rgb, same_pattern.read().rgb)
        policy = camera.read()
        self.assertEqual(policy.rgb.shape, (48, 64, 3))
        self.assertGreater(policy.t_capture_ns, frame.t_capture_ns)

    def test_read_full_frames_are_fresh_and_deterministic_across_cameras(self) -> None:
        first = FakeCamera(64, 48, record_width=128, record_height=72)
        second = FakeCamera(64, 48, record_width=128, record_height=72)
        first.open()
        second.open()
        earlier = first.read_full()
        later = first.read_full()
        other = second.read_full()
        self.assertNotEqual(earlier.rgb.tobytes(), later.rgb.tobytes())
        self.assertEqual(later.t_capture_ns - earlier.t_capture_ns, FRAME_PERIOD_NS)
        self.assertEqual(other.rgb.tobytes(), earlier.rgb.tobytes())
        self.assertEqual(other.t_capture_ns, earlier.t_capture_ns)

    def test_read_full_before_open_and_after_close_are_camera_faults(self) -> None:
        camera = FakeCamera(64, 48, record_width=128, record_height=72)
        fault = camera.read_full()
        self.assertIsInstance(fault, HardwareFault)
        self.assertEqual(fault.kind, "camera")
        camera.open()
        camera.close()
        self.assertIsInstance(camera.read_full(), HardwareFault)

    def test_a_paused_camera_freezes_its_last_full_frame(self) -> None:
        camera = FakeCamera(64, 48, record_width=128, record_height=72)
        camera.open()
        camera.pause()
        fault = camera.read_full()
        self.assertIsInstance(fault, HardwareFault)
        self.assertIn("paused", fault.message)
        camera.resume()
        first = camera.read_full()
        camera.pause()
        frozen = camera.read_full()
        self.assertEqual(frozen.rgb.tobytes(), first.rgb.tobytes())
        self.assertEqual(frozen.t_capture_ns, first.t_capture_ns)
        camera.resume()
        self.assertNotEqual(camera.read_full().rgb.tobytes(), first.rgb.tobytes())


class TestZedReadFull(_ZedTestCase):
    def full_camera(
        self, width: int = 2, height: int = 2, record_width: int = 1280, record_height: int = 720, serial: int = 7
    ) -> ZedCamera:
        camera = ZedCamera(
            serial=serial, width=width, height=height, record_width=record_width, record_height=record_height
        )
        self.addCleanup(camera.close)
        return camera

    def test_record_dimensions_default_to_1280_by_720(self) -> None:
        camera = ZedCamera(serial=7, width=2, height=2)
        self.assertEqual((camera.record_width, camera.record_height), (1280, 720))

    def test_read_full_converts_the_native_bgra_frame_to_rgb8(self) -> None:
        self.sdk.frame[..., 0], self.sdk.frame[..., 1] = 10, 20
        self.sdk.frame[..., 2], self.sdk.frame[..., 3] = 30, 255
        camera = self.full_camera(width=1, height=1, record_width=2, record_height=2)
        self.assertIsNone(camera.open())
        frame = camera.read_full()
        self.assertIsInstance(frame, CameraFrame)
        self.assertEqual(frame.rgb.shape, (2, 2, 3))
        expected = np.array([[[30, 20, 10]]], dtype=np.uint8)
        np.testing.assert_array_equal(frame.rgb, np.broadcast_to(expected, (2, 2, 3)))

    def test_read_full_returns_the_native_hd720_frame_without_resizing(self) -> None:
        self.sdk.frame = np.zeros((720, 1280, 4), dtype=np.uint8)
        self.sdk.frame[100, 200, :3] = [70, 90, 110]
        self.sdk.frame[100, 200, 3] = 255
        camera = self.full_camera(width=4, height=4)
        self.assertIsNone(camera.open())
        full = camera.read_full()
        self.assertEqual(full.rgb.shape, (720, 1280, 3))
        np.testing.assert_array_equal(full.rgb[100, 200], [110, 90, 70])
        self.assertEqual(camera.read().rgb.shape, (4, 4, 3))

    def test_read_full_resizes_only_when_the_record_size_differs(self) -> None:
        self.sdk.frame[..., 2] = [[0, 100], [200, 255]]
        camera = self.full_camera(width=2, height=2, record_width=4, record_height=4)
        self.assertIsNone(camera.open())
        frame = camera.read_full()
        self.assertEqual(frame.rgb.shape, (4, 4, 3))
        self.assertEqual(frame.rgb[0, :, 0].tolist(), [0, 25, 75, 100])
        self.assertEqual(frame.rgb[3, :, 0].tolist(), [200, 214, 241, 255])

    def test_read_full_before_open_is_a_camera_fault(self) -> None:
        camera = self.full_camera()
        fault = camera.read_full()
        self.assertIsInstance(fault, HardwareFault)
        self.assertEqual((fault.kind, "not open" in fault.message), ("camera", True))

    def test_read_full_reports_a_capture_fault(self) -> None:
        camera = self.full_camera()
        self.assertIsNone(camera.open())
        self.sdk.grab_fail_after = 0
        for _ in range(2000):
            result = camera.read_full()
            if isinstance(result, HardwareFault):
                self.assertIn("grab", result.message)
                return
            time.sleep(0.001)
        self.fail("a capture failure was never reported")


if __name__ == "__main__":
    unittest.main()
