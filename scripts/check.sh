#!/usr/bin/env bash
# The proving command for the workspace: lint, types, every package's tests,
# and the cross-package architecture tests.
#
# On the station, where franky/pyzed/pyrobotiqgripper are installed into the
# venv by hand, run with NEODROID_UV_SYNC_ARGS=--inexact so the sync does not
# remove them:   NEODROID_UV_SYNC_ARGS=--inexact ./scripts/check.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# shellcheck disable=SC2086
uv sync --group dev ${NEODROID_UV_SYNC_ARGS:-}
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check \
  packages/neodroid-protocol/src \
  packages/neodroid-artoo/src \
  packages/neodroid-threepio/src \
  tests

for package in packages/neodroid-protocol packages/neodroid-artoo packages/neodroid-threepio; do
  (cd "$package" && uv run --no-sync python -m unittest discover -s tests -t .)
done

uv run --no-sync python -m unittest discover -s tests -t .
