"""Package smoke test; the client tests arrive with W3."""

from __future__ import annotations

import unittest

import threepio


class TestPackage(unittest.TestCase):
    def test_version_is_exposed(self) -> None:
        self.assertIsInstance(threepio.__version__, str)


if __name__ == "__main__":
    unittest.main()
