"""The fake camera's observable pause behaviour."""

from __future__ import annotations

import unittest

from artoo.cameras.fake import FakeCamera


class TestFakeCameraPause(unittest.TestCase):
    def test_pause_freezes_the_last_frame(self) -> None:
        camera = FakeCamera()
        camera.open()
        first = camera.read()
        camera.pause()
        frozen_a, frozen_b = camera.read(), camera.read()
        self.assertEqual(frozen_a.rgb.tobytes(), first.rgb.tobytes())
        self.assertEqual(frozen_a.t_capture_ns, first.t_capture_ns)
        self.assertEqual(frozen_b.t_capture_ns, first.t_capture_ns)
        camera.resume()
        fresh = camera.read()
        self.assertNotEqual(fresh.rgb.tobytes(), first.rgb.tobytes())
        self.assertGreater(fresh.t_capture_ns, first.t_capture_ns)

    def test_pause_before_the_first_frame_is_a_fault(self) -> None:
        camera = FakeCamera()
        camera.open()
        camera.pause()
        fault = camera.read()
        self.assertEqual(fault.kind, "camera")
        self.assertIn("paused", fault.message)


if __name__ == "__main__":
    unittest.main()
