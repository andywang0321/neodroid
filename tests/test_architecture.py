"""Architecture tests: the budgets and import boundaries the packages claim.

A convention that is not a test is a suggestion. These tests scan the source
trees with ``ast`` so they do not import (or require) the packages.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ROOT / "packages"
MAX_FILE_LINES = 300
MAX_FUNCTION_LINES = 30

PROTOCOL_FORBIDDEN = {"numpy", "websockets", "websocket", "torch", "franky", "artoo", "threepio"}
PURE_FORBIDDEN = {"time", "random", "socket", "subprocess"}
ARTOO_FORBIDDEN = {"threepio"}
THREEPIO_FORBIDDEN = {"artoo", "websockets", "torch", "franky", "pandas"}


def package_sources() -> list[Path]:
    return sorted(path for path in PACKAGES.glob("*/src/**/*.py") if "__pycache__" not in path.parts)


def package_tests() -> list[Path]:
    return sorted(path for path in PACKAGES.glob("*/tests/**/*.py") if "__pycache__" not in path.parts)


def imported_names(path: Path) -> set:
    tree = ast.parse(path.read_text())
    names: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


class TestFileBudget(unittest.TestCase):
    def test_files_stay_within_budget(self) -> None:
        for path in package_sources() + package_tests():
            lines = len(path.read_text().splitlines())
            self.assertLessEqual(lines, MAX_FILE_LINES, f"{path.relative_to(ROOT)} has {lines} lines")


class TestFunctionBudget(unittest.TestCase):
    def test_public_functions_stay_within_budget(self) -> None:
        for path in package_sources() + package_tests():
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if node.name.startswith("_"):
                    continue
                assert node.end_lineno is not None
                size = node.end_lineno - node.lineno + 1
                self.assertLessEqual(size, MAX_FUNCTION_LINES, f"{path.relative_to(ROOT)}:{node.name} has {size} lines")


class TestImportBoundaries(unittest.TestCase):
    def _assert_disjoint(self, paths: list, forbidden: set) -> None:
        for path in paths:
            overlap = imported_names(path) & forbidden
            self.assertFalse(overlap, f"{path.relative_to(ROOT)} imports {sorted(overlap)}")

    def test_protocol_stays_pure_and_stdlib(self) -> None:
        self._assert_disjoint(sorted((PACKAGES / "neodroid-protocol/src").rglob("*.py")), PROTOCOL_FORBIDDEN)
        self._assert_disjoint(sorted((PACKAGES / "neodroid-protocol/src").rglob("*.py")), PURE_FORBIDDEN)

    def test_artoo_does_not_depend_on_the_client(self) -> None:
        self._assert_disjoint(sorted((PACKAGES / "neodroid-artoo/src").rglob("*.py")), ARTOO_FORBIDDEN)

    def test_threepio_does_not_depend_on_the_station(self) -> None:
        self._assert_disjoint(sorted((PACKAGES / "neodroid-threepio/src").rglob("*.py")), THREEPIO_FORBIDDEN)


if __name__ == "__main__":
    unittest.main()
