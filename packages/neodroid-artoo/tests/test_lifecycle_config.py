"""The optional ``[lifecycle]`` config section: parsing and validation."""

from __future__ import annotations

import unittest
from pathlib import Path

from artoo.config import load_config, parse_station_config


class TempConfigCase(unittest.TestCase):
    def setUp(self) -> None:
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def write(self, text: str, name: str = "artoo.toml") -> Path:
        path = self.directory / name
        path.write_text(text, encoding="utf-8")
        return path


class TestLifecycleConfig(TempConfigCase):
    def test_defaults_are_always_on_and_valid(self) -> None:
        config, problems = parse_station_config({})
        self.assertEqual(problems, [])
        self.assertTrue(config.lifecycle.warm_on_boot)
        self.assertEqual(config.lifecycle.idle_grace_s, 300.0)
        self.assertIsNone(config.lifecycle.park_joints)

    def test_lifecycle_section_is_parsed(self) -> None:
        text = """
[lifecycle]
warm_on_boot = false
idle_grace_s = 12.5
connect_timeout_s = 4.0
park_joints = [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.0]
"""
        loaded = load_config(self.write(text))
        self.assertEqual(loaded.problems, ())
        assert loaded.config is not None
        self.assertFalse(loaded.config.lifecycle.warm_on_boot)
        self.assertEqual(loaded.config.lifecycle.idle_grace_s, 12.5)
        self.assertEqual(loaded.config.lifecycle.connect_timeout_s, 4.0)
        self.assertEqual(len(loaded.config.lifecycle.park_joints or ()), 7)

    def test_unknown_lifecycle_key_is_rejected(self) -> None:
        loaded = load_config(self.write("[lifecycle]\nidle_grace_s = 3.0\nnope = 1\n"))
        self.assertTrue(any("unknown key lifecycle.nope" in problem for problem in loaded.problems))

    def test_bad_lifecycle_values_are_values(self) -> None:
        for text in (
            "[lifecycle]\nidle_grace_s = 0.0\n",
            "[lifecycle]\nconnect_timeout_s = -1.0\n",
            "[lifecycle]\nwarm_on_boot = 1\n",
            "[lifecycle]\npark_joints = [0.0, 0.0]\n",
            "[lifecycle]\npark_joints = [9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n",
        ):
            with self.subTest(text=text):
                loaded = load_config(self.write(text))
                self.assertTrue(loaded.problems, text)
