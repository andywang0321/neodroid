#!/usr/bin/env bash
# The proving command for the workspace: lint, types, every package's tests,
# and the cross-package architecture tests.
set -euo pipefail
cd "$(dirname "$0")/.."

uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run ty check \
  packages/neodroid-protocol/src \
  packages/neodroid-artoo/src \
  packages/neodroid-threepio/src \
  tests

for package in packages/neodroid-protocol packages/neodroid-artoo packages/neodroid-threepio; do
  (cd "$package" && uv run python -m unittest discover -s tests -t .)
done

uv run python -m unittest discover -s tests -t .
