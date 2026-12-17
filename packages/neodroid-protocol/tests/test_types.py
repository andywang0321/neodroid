"""Type-level contract tests (the protocol codec tests arrive with W1)."""

from __future__ import annotations

import unittest

from neodroid_protocol import types


class TestVersion(unittest.TestCase):
    def test_same_major_is_compatible(self) -> None:
        self.assertTrue(types.is_compatible_version("2.0"))
        self.assertTrue(types.is_compatible_version("2.7.3"))

    def test_other_major_and_garbage_are_not(self) -> None:
        self.assertFalse(types.is_compatible_version("1.0"))
        self.assertFalse(types.is_compatible_version("v2"))
        self.assertFalse(types.is_compatible_version(""))


class TestConstants(unittest.TestCase):
    def test_frame_constants(self) -> None:
        self.assertEqual(types.FRAME_MAGIC, 0x4E)
        self.assertEqual(types.FRAME_HEADER_BYTES, 24)

    def test_defaults(self) -> None:
        self.assertEqual(types.DEFAULT_PORT, 9090)
        self.assertEqual(types.DEFAULT_RATE_HZ, 15.0)
        self.assertEqual(types.DEFAULT_DATASETS_PORT, 9091)
        self.assertEqual(types.RECORDING_FORMATS, ("v2.1", "v3.0"))


if __name__ == "__main__":
    unittest.main()
