"""Package smoke test; the mock-station tests arrive with W2."""

from __future__ import annotations

import unittest

import artoo


class TestPackage(unittest.TestCase):
    def test_version_is_exposed(self) -> None:
        self.assertIsInstance(artoo.__version__, str)


if __name__ == "__main__":
    unittest.main()
