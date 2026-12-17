"""Import boundaries: the recording control path never pulls the heavy writer stack."""

from __future__ import annotations

import subprocess
import sys
import unittest

MODULES = (
    "artoo.recording.recorder",
    "artoo.recording.service",
    "artoo.recording.settings",
    "artoo.recording.store",
    "artoo.recording.values",
    "artoo.cli",
)


class TestRecordingImports(unittest.TestCase):
    def test_control_path_does_not_import_pyarrow_or_av(self) -> None:
        code = (
            "import importlib, sys\n"
            f"for name in {MODULES!r}:\n"
            "    importlib.import_module(name)\n"
            "assert 'pyarrow' not in sys.modules, 'pyarrow was imported eagerly'\n"
            "assert 'av' not in sys.modules, 'av was imported eagerly'\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
