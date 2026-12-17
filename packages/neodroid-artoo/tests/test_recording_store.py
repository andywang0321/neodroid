"""The dataset store: safe names, v2.1/v3.0 summaries, tasks and deletion."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from artoo.recording import store
from artoo.recording.store import (
    dataset_dir,
    dataset_format,
    delete_dataset,
    dir_size,
    is_valid_name,
    list_datasets,
    read_tasks,
)

from tests.dataset_fixtures import write_dataset


class TestNames(unittest.TestCase):
    def test_safe_names_match_the_http_rule(self) -> None:
        for name in ("demo", "A1", "a.b-c_1", "0", "x" * 64):
            with self.subTest(name=name):
                self.assertTrue(is_valid_name(name))

    def test_unsafe_names_are_rejected(self) -> None:
        names = ("", ".", "..", "../escape", "a/b", "a b", "-lead", ".hidden", "a\\b", "a\x00b", None, 7)
        for name in names:
            with self.subTest(name=name):
                self.assertFalse(is_valid_name(name))


class TestStore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "datasets"
        self.root.mkdir()

    def test_v21_summary_comes_from_info_json_and_tasks_jsonl(self) -> None:
        directory = write_dataset(self.root, "alpha", "v2.1", tasks=("pick up the block", "sort"))
        summaries = list_datasets(self.root)
        self.assertEqual(len(summaries), 1)
        summary = summaries[0]
        self.assertEqual(list(summary), ["name", "format", "episodes", "frames", "tasks", "size_bytes"])
        self.assertEqual(summary["name"], "alpha")
        self.assertEqual(summary["format"], "v2.1")
        self.assertEqual((summary["episodes"], summary["frames"]), (1, 3))
        self.assertEqual(summary["tasks"], ["pick up the block", "sort"])
        self.assertEqual(summary["size_bytes"], dir_size(directory))
        self.assertGreater(summary["size_bytes"], 0)

    def test_v30_summary_reads_the_same_info_fields(self) -> None:
        write_dataset(self.root, "beta", "v3.0", episodes=2, frames=10)
        summary = list_datasets(self.root)[0]
        self.assertEqual((summary["format"], summary["episodes"], summary["frames"]), ("v3.0", 2, 10))
        self.assertEqual(summary["tasks"], [])

    def test_list_orders_by_name_and_skips_non_datasets(self) -> None:
        write_dataset(self.root, "zeta")
        write_dataset(self.root, "alpha")
        (self.root / "notes").mkdir()
        (self.root / "loose.txt").write_text("x", encoding="utf-8")
        write_dataset(self.root, "bad name")
        broken = self.root / "broken" / "meta"
        broken.mkdir(parents=True)
        (broken / "info.json").write_text("not json", encoding="utf-8")
        (self.root / "noinfo").mkdir()
        self.assertEqual([item["name"] for item in list_datasets(self.root)], ["alpha", "zeta"])
        self.assertEqual(list_datasets(self.root / "missing"), [])
        self.assertIsNone(store.read_summary(self.root / "noinfo"))
        self.assertIsNone(store.read_info(self.root / "broken"))

    def test_tasks_are_ordered_by_task_index(self) -> None:
        directory = write_dataset(self.root, "demo", tasks=())
        rows = [
            {"task_index": 2, "task": "third"},
            {"task_index": 0, "task": "first"},
            {"task_index": 1, "task": "second"},
        ]
        lines = "\n".join(json.dumps(row) for row in rows) + "\n"
        (directory / "meta" / "tasks.jsonl").write_text(lines, encoding="utf-8")
        self.assertEqual(read_tasks(directory / "meta"), ["first", "second", "third"])
        self.assertEqual(list_datasets(self.root)[0]["tasks"], ["first", "second", "third"])

    def test_v30_tasks_parquet_is_read_when_pyarrow_is_available(self) -> None:
        directory = write_dataset(self.root, "beta", "v3.0", tasks=())
        (directory / "meta" / "tasks.parquet").write_bytes(b"parquet")
        table = _FakeTable({"task": ["second", "first"], "task_index": [1, 0]})
        with patch.dict(sys.modules, _fake_pyarrow(table)):
            self.assertEqual(read_tasks(directory / "meta"), ["first", "second"])
        self.assertEqual(read_tasks(directory / "meta"), [])

    def test_dataset_format_and_dir_only_resolve_inside_the_root(self) -> None:
        directory = write_dataset(self.root, "alpha", "v2.1")
        self.assertEqual(dataset_format(self.root, "alpha"), "v2.1")
        self.assertIsNone(dataset_format(self.root, "missing"))
        self.assertIsNone(dataset_format(self.root, "../alpha"))
        self.assertEqual(dataset_dir(self.root, "alpha"), directory.resolve())
        self.assertIsNone(dataset_dir(self.root, "missing"))
        self.assertIsNone(dataset_dir(self.root, "../alpha"))
        self.assertEqual(store.root_path(self.root).resolve(), self.root.resolve())

    def test_delete_removes_the_dataset_and_nothing_else(self) -> None:
        directory = write_dataset(self.root, "alpha")
        write_dataset(self.root, "keep")
        self.assertTrue(delete_dataset(self.root, "alpha"))
        self.assertFalse(directory.exists())
        self.assertTrue((self.root / "keep").is_dir())
        self.assertFalse(delete_dataset(self.root, "alpha"))
        self.assertFalse(delete_dataset(self.root, "../outside"))

    def test_a_symlink_pointing_outside_is_not_listed_or_deleted(self) -> None:
        outside = write_dataset(Path(self.tmp.name), "outside")
        (self.root / "linked").symlink_to(outside)
        self.assertIsNone(dataset_dir(self.root, "linked"))
        self.assertEqual(list_datasets(self.root), [])
        self.assertFalse(delete_dataset(self.root, "linked"))
        self.assertTrue((outside / "meta" / "info.json").is_file())

    def test_dir_size_sums_nested_files(self) -> None:
        directory = write_dataset(self.root, "alpha", payload_bytes=10)
        expected = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
        self.assertEqual(dir_size(directory), expected)
        self.assertGreaterEqual(dir_size(directory), 10)


class _Column:
    def __init__(self, values: list[object]) -> None:
        self._values = values

    def to_pylist(self) -> list[object]:
        return list(self._values)


class _FakeTable:
    def __init__(self, columns: dict[str, list[object]]) -> None:
        self._columns = {key: list(value) for key, value in columns.items()}
        self.column_names = list(columns)

    def column(self, name: str) -> _Column:
        return _Column(self._columns[name])


def _fake_pyarrow(table: _FakeTable) -> dict[str, types.ModuleType]:
    pyarrow = types.ModuleType("pyarrow")
    parquet = types.ModuleType("pyarrow.parquet")
    parquet.read_table = lambda path, columns=None: table  # type: ignore[attr-defined]
    pyarrow.parquet = parquet  # type: ignore[attr-defined]
    return {"pyarrow": pyarrow, "pyarrow.parquet": parquet}


if __name__ == "__main__":
    unittest.main()
