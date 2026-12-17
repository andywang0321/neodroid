"""Package smoke test and the public surface the acceptance test relies on."""

from __future__ import annotations

import unittest

import threepio


class TestPackage(unittest.TestCase):
    def test_version_is_exposed(self) -> None:
        self.assertIsInstance(threepio.__version__, str)

    def test_public_surface_is_importable_at_package_level(self) -> None:
        for name in (
            "Robot",
            "ChunkedPolicy",
            "ThreepioError",
            "Disconnected",
            "SessionBusy",
            "ProtocolError",
            "ActionTimeout",
            "StationError",
            "RecordingError",
            "DatasetError",
            "RecordingHandle",
            "DEFAULT_ACTION_MODE",
            "JOINT_VELOCITY_MODE",
            "CARTESIAN_VELOCITY_MODE",
        ):
            self.assertTrue(hasattr(threepio, name), name)
        self.assertTrue(issubclass(threepio.SessionBusy, threepio.ThreepioError))
        self.assertGreaterEqual(
            set(threepio.__all__),
            {"Robot", "ChunkedPolicy", "SessionBusy", "RecordingError", "DatasetError"},
        )
        self.assertTrue(issubclass(threepio.RecordingError, threepio.ThreepioError))
        self.assertTrue(issubclass(threepio.DatasetError, threepio.ThreepioError))


if __name__ == "__main__":
    unittest.main()
