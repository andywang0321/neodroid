"""Mock-station configuration and its validation.

A bad configuration is a value (``config_problems``) so ``main`` can report it
and exit without raising. The CLI options are parsed here because they are the
only source of a configuration.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Sequence

from neodroid_protocol.types import (
    DEFAULT_ACTION_TIMEOUT_S,
    DEFAULT_PORT,
    DEFAULT_RATE_HZ,
)

MIN_PORT = 1
MAX_PORT = 65535
DEFAULT_IMAGE_WIDTH = 320
DEFAULT_IMAGE_HEIGHT = 180


@dataclass(frozen=True)
class MockConfig:
    """Every knob the mock station exposes."""

    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    rate_hz: float = DEFAULT_RATE_HZ
    image_width: int = DEFAULT_IMAGE_WIDTH
    image_height: int = DEFAULT_IMAGE_HEIGHT
    action_timeout_s: float = DEFAULT_ACTION_TIMEOUT_S


def config_problems(config: MockConfig) -> list[str]:
    """Return every reason ``config`` cannot serve; an empty list means valid."""
    problems: list[str] = []
    if not isinstance(config.host, str) or not config.host:
        problems.append("host must be a non-empty string")
    if not _is_int(config.port) or not MIN_PORT <= config.port <= MAX_PORT:
        problems.append(f"port must be an integer in {MIN_PORT}..{MAX_PORT}, got {config.port!r}")
    if not _is_positive_finite(config.rate_hz):
        problems.append(f"rate_hz must be finite and positive, got {config.rate_hz!r}")
    if not _is_int(config.image_width) or config.image_width <= 0:
        problems.append(f"image_width must be a positive integer, got {config.image_width!r}")
    if not _is_int(config.image_height) or config.image_height <= 0:
        problems.append(f"image_height must be a positive integer, got {config.image_height!r}")
    if not _is_positive_finite(config.action_timeout_s):
        problems.append(f"action_timeout_s must be finite and positive, got {config.action_timeout_s!r}")
    return problems


def parse_config(argv: Sequence[str] | None = None) -> MockConfig:
    """Parse the ``python -m artoo.mock`` command line into a configuration."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    return MockConfig(
        host=args.host,
        port=args.port,
        rate_hz=args.rate,
        image_width=args.image_width,
        image_height=args.image_height,
        action_timeout_s=args.action_timeout,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="artoo-mock", description="neodroid mock station")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"TCP port (default {DEFAULT_PORT})")
    parser.add_argument("--rate", type=float, default=DEFAULT_RATE_HZ, help="control rate in Hz")
    parser.add_argument("--image-width", type=int, default=DEFAULT_IMAGE_WIDTH, help="camera width in pixels")
    parser.add_argument("--image-height", type=int, default=DEFAULT_IMAGE_HEIGHT, help="camera height in pixels")
    parser.add_argument(
        "--action-timeout",
        type=float,
        default=DEFAULT_ACTION_TIMEOUT_S,
        help="seconds without a request before the session is closed",
    )
    return parser


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_positive_finite(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value > 0
