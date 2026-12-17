"""Fake and ZED camera backends (contract §2/§5) and the bilinear resize helper."""

from __future__ import annotations

import importlib
import sys
import threading
import time
import types
import unittest
from functools import partial
from unittest import mock

import numpy as np
from artoo.cameras import zed as zed_module
from artoo.cameras.fake import FRAME_PERIOD_NS, FakeCamera
from artoo.cameras.zed import CAPTURE_THREAD_NAME, ZedCamera, bilinear_resize
from artoo.hardware.contract import CameraFrame, HardwareFault


class _FakeInitParameters:
    """Records the fields ``ZedCamera`` sets on ``pyzed.sl.InitParameters``."""

    def __init__(self, sdk: _FakeSdk) -> None:
        self.camera_resolution: object = None
        self.camera_fps: object = None
        self.depth_mode: object = None
        self.serial: int | None = None
        sdk.inits.append(self)

    def set_from_serial_number(self, serial: int) -> None:
        self.serial = serial


class _FakeMat:
    """A ``pyzed.sl.Mat`` whose pixels are whatever the sdk says."""

    def __init__(self, sdk: _FakeSdk) -> None:
        self.sdk = sdk

    def get_data(self) -> np.ndarray:
        return self.sdk.frame


class _FakeDevice:
    """A scriptable ``pyzed.sl.Camera``; behaviour is configured on its sdk."""

    def __init__(self, sdk: _FakeSdk) -> None:
        self.sdk = sdk
        self.opened_with: _FakeInitParameters | None = None
        self.closed = False
        self.grabs = 0
        self.views: list[object] = []
        sdk.devices.append(self)

    def open(self, init: _FakeInitParameters) -> object:
        self.opened_with = init
        return self.sdk.module.ERROR_CODE.SUCCESS if self.sdk.open_error is None else self.sdk.open_error

    def grab(self) -> object:
        if self.sdk.grab_event is not None:
            self.sdk.grab_event.wait(5.0)
        self.grabs += 1
        if self.sdk.grab_fail_after is not None and self.grabs > self.sdk.grab_fail_after:
            return "GRAB_ERROR"
        return self.sdk.module.ERROR_CODE.SUCCESS

    def retrieve_image(self, mat: _FakeMat, view: object) -> None:
        self.views.append(view)
        if self.sdk.retrieve_error is not None:
            raise self.sdk.retrieve_error

    def close(self) -> None:
        self.closed = True


class _FakeSdk:
    """Replaces ``pyzed`` and ``pyzed.sl`` in ``sys.modules`` for one test."""

    def __init__(self) -> None:
        self.frame = np.zeros((2, 2, 4), dtype=np.uint8)
        self.inits: list[_FakeInitParameters] = []
        self.devices: list[_FakeDevice] = []
        self.open_error: object | None = None
        self.grab_fail_after: int | None = None
        self.retrieve_error: Exception | None = None
        self.grab_event: threading.Event | None = None
        self.module = types.ModuleType("pyzed.sl")
        self.module.InitParameters = partial(_FakeInitParameters, self)
        self.module.Camera = partial(_FakeDevice, self)
        self.module.Mat = partial(_FakeMat, self)
        self.module.ERROR_CODE = types.SimpleNamespace(SUCCESS="SUCCESS")
        self.module.RESOLUTION = types.SimpleNamespace(HD720="HD720")
        self.module.DEPTH_MODE = types.SimpleNamespace(NONE="NONE")
        self.module.VIEW = types.SimpleNamespace(LEFT="LEFT")
        self.parent = types.ModuleType("pyzed")
        self.parent.sl = self.module


class _ZedTestCase(unittest.TestCase):
    """Installs the fake sdk and closes any camera a test opens."""

    def setUp(self) -> None:
        self.sdk = _FakeSdk()
        patcher = mock.patch.dict(sys.modules, {"pyzed": self.sdk.parent, "pyzed.sl": self.sdk.module})
        patcher.start()
        self.addCleanup(patcher.stop)

    def camera(self, width: int = 2, height: int = 2, serial: int = 7) -> ZedCamera:
        camera = ZedCamera(serial=serial, width=width, height=height)
        self.addCleanup(camera.close)
        return camera


class TestImportBoundary(unittest.TestCase):
    def test_importing_zed_does_not_import_pyzed(self) -> None:
        sys.modules.pop("pyzed", None)
        sys.modules.pop("pyzed.sl", None)
        importlib.reload(zed_module)
        self.assertNotIn("pyzed", sys.modules)


class TestFakeCamera(unittest.TestCase):
    def test_frames_are_fresh_uint8_rgb_and_timestamps_advance(self) -> None:
        camera = FakeCamera()
        self.assertIsNone(camera.open())
        frames = [camera.read() for _ in range(3)]
        for frame in frames:
            self.assertIsInstance(frame, CameraFrame)
            self.assertEqual(frame.rgb.shape, (180, 320, 3))
            self.assertEqual(frame.rgb.dtype, np.uint8)
        self.assertEqual(len({frame.rgb.tobytes() for frame in frames}), 3)
        stamps = [frame.t_capture_ns for frame in frames]
        self.assertTrue(all(later - earlier == FRAME_PERIOD_NS for earlier, later in zip(stamps, stamps[1:])))

    def test_reads_are_deterministic_and_size_is_configurable(self) -> None:
        first, second = FakeCamera(64, 48), FakeCamera(64, 48)
        first.open()
        second.open()
        for _ in range(4):
            left, right = first.read(), second.read()
            self.assertEqual(left.rgb.tobytes(), right.rgb.tobytes())
            self.assertEqual(left.t_capture_ns, right.t_capture_ns)
        self.assertEqual(left.rgb.shape, (48, 64, 3))

    def test_read_before_open_and_after_close_are_camera_faults(self) -> None:
        camera = FakeCamera()
        fault = camera.read()
        self.assertEqual((fault.kind, "not open" in fault.message), ("camera", True))
        camera.open()
        camera.close()
        self.assertIsInstance(camera.read(), HardwareFault)


class TestBilinearResize(unittest.TestCase):
    def test_same_size_is_an_exact_copy(self) -> None:
        image = np.arange(2 * 2 * 3, dtype=np.uint8).reshape(2, 2, 3)
        resized = bilinear_resize(image, 2, 2)
        self.assertEqual(resized.dtype, np.uint8)
        np.testing.assert_array_equal(resized, image)
        self.assertFalse(np.shares_memory(resized, image))

    def test_two_by_two_to_one_by_one_is_the_mean(self) -> None:
        image = np.array([[[0, 10, 20], [30, 40, 50]], [[60, 70, 80], [90, 100, 110]]], dtype=np.uint8)
        np.testing.assert_array_equal(bilinear_resize(image, 1, 1), np.array([[[45, 55, 65]]], dtype=np.uint8))

    def test_upscale_matches_known_pixels(self) -> None:
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        image[..., 0] = [[0, 100], [200, 255]]
        image[..., 1] = 7
        image[..., 2] = 9
        resized = bilinear_resize(image, 4, 4)
        self.assertEqual(resized.shape, (4, 4, 3))
        self.assertEqual(resized[0, :, 0].tolist(), [0, 25, 75, 100])
        self.assertEqual(resized[3, :, 0].tolist(), [200, 214, 241, 255])
        self.assertTrue(np.all(resized[:, :, 1] == 7))

    def test_constant_images_stay_constant(self) -> None:
        image = np.full((3, 5, 3), 42, dtype=np.uint8)
        resized = bilinear_resize(image, 9, 4)
        self.assertEqual(resized.shape, (4, 9, 3))
        self.assertTrue(np.all(resized == 42))


class TestZedCamera(_ZedTestCase):
    def test_open_configures_hd720_no_depth_and_serial(self) -> None:
        camera = self.camera(serial=1234)
        self.assertIsNone(camera.open())
        init, device = self.sdk.inits[0], self.sdk.devices[0]
        self.assertEqual((init.camera_resolution, init.camera_fps, init.depth_mode), ("HD720", 30, "NONE"))
        self.assertEqual(init.serial, 1234)
        self.assertIs(device.opened_with, init)
        self.assertEqual(device.views[0], "LEFT")

    def test_open_starts_and_close_joins_the_capture_thread(self) -> None:
        camera = self.camera()
        self.assertIsNone(camera.open())
        self.assertIsNone(camera.open())
        self.assertEqual(len(self.sdk.devices), 1)
        thread = camera._thread
        self.assertIsNotNone(thread)
        self.assertEqual(thread.name, CAPTURE_THREAD_NAME)
        self.assertTrue(thread.is_alive())
        self.assertGreater(self.sdk.devices[0].grabs, 0)
        camera.close()
        self.assertFalse(thread.is_alive())
        self.assertIsNone(camera._thread)
        self.assertTrue(self.sdk.devices[0].closed)
        self.assertIsNone(camera.open())
        self.assertIsInstance(camera.read(), CameraFrame)
        self.assertEqual(len(self.sdk.devices), 2)

    def test_bgra_becomes_rgb8(self) -> None:
        self.sdk.frame[..., 0], self.sdk.frame[..., 1] = 10, 20
        self.sdk.frame[..., 2], self.sdk.frame[..., 3] = 30, 255
        camera = self.camera(width=1, height=1)
        self.assertIsNone(camera.open())
        np.testing.assert_array_equal(camera.read().rgb, np.array([[[30, 20, 10]]], dtype=np.uint8))

    def test_resize_reaches_the_requested_size_with_a_monotonic_stamp(self) -> None:
        self.sdk.frame[..., 2] = [[0, 100], [200, 255]]
        camera = self.camera(width=4, height=4)
        camera.open()
        frame = camera.read()
        self.assertEqual(frame.rgb.shape, (4, 4, 3))
        self.assertEqual(frame.rgb[0, :, 0].tolist(), [0, 25, 75, 100])
        self.assertEqual(frame.rgb[3, :, 0].tolist(), [200, 214, 241, 255])
        self.assertIsInstance(frame.t_capture_ns, int)
        self.assertGreater(frame.t_capture_ns, 0)
        self.assertGreaterEqual(camera.read().t_capture_ns, frame.t_capture_ns)


class TestZedCameraFaults(_ZedTestCase):
    def test_read_before_open_and_after_close_are_camera_faults(self) -> None:
        camera = self.camera()
        fault = camera.read()
        self.assertEqual((fault.kind, "not open" in fault.message), ("camera", True))
        camera.open()
        camera.close()
        fault = camera.read()
        self.assertEqual((fault.kind, "not open" in fault.message), ("camera", True))

    def test_missing_sdk_is_a_camera_fault(self) -> None:
        with mock.patch.dict(sys.modules):
            # None in sys.modules makes ``import pyzed.sl`` raise ImportError even
            # where the real ZED SDK is installed (e.g. on bb8).
            sys.modules["pyzed"] = None
            sys.modules["pyzed.sl"] = None
            fault = ZedCamera(serial=0, width=2, height=2).open()
        self.assertIsInstance(fault, HardwareFault)
        self.assertEqual(fault.kind, "camera")
        self.assertIn("pyzed", fault.message)

    def test_open_failure_is_a_camera_fault_and_closes_the_sdk_camera(self) -> None:
        self.sdk.open_error = "ERROR"
        fault = self.camera().open()
        self.assertIsInstance(fault, HardwareFault)
        self.assertEqual((fault.kind, "open" in fault.message), ("camera", True))
        self.assertTrue(self.sdk.devices[-1].closed)

    def test_grab_failure_while_waiting_for_the_first_frame_is_a_fault(self) -> None:
        self.sdk.grab_fail_after = 0
        camera = self.camera()
        fault = camera.open()
        self.assertIsInstance(fault, HardwareFault)
        self.assertIn("grab", fault.message)
        self.assertIsNone(camera._thread)

    def test_retrieve_failure_is_a_camera_fault(self) -> None:
        self.sdk.retrieve_error = RuntimeError("boom")
        fault = self.camera().open()
        self.assertIsInstance(fault, HardwareFault)
        self.assertIn("boom", fault.message)

    def test_capture_failure_after_the_first_frame_is_reported(self) -> None:
        camera = self.camera()
        self.assertIsNone(camera.open())
        self.sdk.grab_fail_after = 0
        for _ in range(2000):
            result = camera.read()
            if isinstance(result, HardwareFault):
                self.assertIn("grab", result.message)
                return
            time.sleep(0.001)
        self.fail("a capture failure was never reported")

    def test_no_first_frame_times_out(self) -> None:
        event = threading.Event()
        self.sdk.grab_event = event
        self.addCleanup(event.set)
        with (
            mock.patch.object(zed_module, "FIRST_FRAME_TIMEOUT_S", 0.05),
            mock.patch.object(zed_module, "JOIN_TIMEOUT_S", 0.05),
        ):
            fault = self.camera().open()
        self.assertIsInstance(fault, HardwareFault)
        self.assertIn("timeout", fault.message)


if __name__ == "__main__":
    unittest.main()
