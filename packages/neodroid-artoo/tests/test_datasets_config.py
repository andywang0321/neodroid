"""The ``[datasets]`` config section: defaults, parsing, validation and root expansion."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

from artoo.config import parse_station_config, station_config_problems
from artoo.datasets_config import DatasetsConfig, datasets_problems
from artoo.recording.store import root_path


class TestDatasetsConfig(unittest.TestCase):
    def assert_problem(self, datasets: object, needle: str) -> None:
        problems = datasets_problems(datasets)
        self.assertTrue(any(needle in problem for problem in problems), problems)

    def test_missing_section_uses_the_documented_defaults(self) -> None:
        config, problems = parse_station_config({})
        self.assertEqual(problems, [])
        self.assertEqual(config.datasets, DatasetsConfig())
        self.assertEqual(config.datasets.root, "~/neodroid-datasets")
        self.assertEqual((config.datasets.host, config.datasets.port), ("0.0.0.0", 9091))
        self.assertEqual((config.datasets.min_free_gb, config.datasets.abort_free_gb), (10.0, 2.0))

    def test_the_section_overrides_every_field_and_port_zero_disables_the_service(self) -> None:
        raw = {
            "datasets": {
                "root": "/data/shots",
                "host": "127.0.0.1",
                "port": 0,
                "min_free_gb": 20,
                "abort_free_gb": 3,
            }
        }
        config, problems = parse_station_config(raw)
        self.assertEqual(problems, [])
        self.assertEqual(
            config.datasets,
            DatasetsConfig(root="/data/shots", host="127.0.0.1", port=0, min_free_gb=20.0, abort_free_gb=3.0),
        )
        self.assertEqual(station_config_problems(config), [])

    def test_unknown_key_is_rejected(self) -> None:
        _, problems = parse_station_config({"datasets": {"mystery": 1}})
        self.assertTrue(any("unknown key datasets.mystery" in problem for problem in problems), problems)

    def test_bad_values_are_reported_as_problems(self) -> None:
        base = DatasetsConfig()
        cases = (
            (replace(base, root=""), "datasets.root"),
            (replace(base, root="   "), "datasets.root"),
            (replace(base, host=""), "datasets.host"),
            (replace(base, port=-1), "datasets.port"),
            (replace(base, port=65536), "datasets.port"),
            (replace(base, port=True), "datasets.port"),
            (replace(base, min_free_gb=0.0), "datasets.min_free_gb"),
            (replace(base, min_free_gb=float("inf")), "datasets.min_free_gb"),
            (replace(base, abort_free_gb=-1.0), "datasets.abort_free_gb"),
            (replace(base, abort_free_gb=11.0), "datasets.abort_free_gb"),
        )
        for datasets, needle in cases:
            with self.subTest(needle=needle):
                self.assert_problem(datasets, needle)

    def test_a_non_table_value_is_a_problem(self) -> None:
        self.assertEqual(datasets_problems("nope"), ["datasets must be a [datasets] table"])

    def test_abort_space_above_min_space_fails_station_validation(self) -> None:
        config, problems = parse_station_config({"datasets": {"min_free_gb": 1.0, "abort_free_gb": 5.0}})
        self.assertTrue(any("datasets.abort_free_gb" in problem for problem in problems), problems)
        self.assertTrue(any("datasets.abort_free_gb" in problem for problem in station_config_problems(config)))

    def test_root_expands_tilde(self) -> None:
        self.assertEqual(root_path("~/neodroid-datasets"), Path.home() / "neodroid-datasets")


if __name__ == "__main__":
    unittest.main()
