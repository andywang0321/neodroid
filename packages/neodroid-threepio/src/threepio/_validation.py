"""Small argument checks shared by ``Robot`` (image size, rate, timeout)."""

from __future__ import annotations

import math
from typing import Any

from .exceptions import ProtocolError

DEFAULT_IMAGE_SIZE = (320, 180)


def image_size(value: tuple[int, int] | None) -> tuple[int, int]:
    """Validate the requested image size, defaulting to the DROID resolution."""
    if value is None:
        return DEFAULT_IMAGE_SIZE
    try:
        width, height = value
    except (TypeError, ValueError) as exc:
        raise ProtocolError("image_size must be a (width, height) pair") from exc
    if not _positive_int(width) or not _positive_int(height):
        raise ProtocolError("image_size must contain positive integers")
    return width, height


def check_rate(rate: float) -> None:
    """Reject a rate that is not a finite positive number."""
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(float(rate)) or rate <= 0:
        raise ProtocolError("rate must be a finite positive number")


def check_timeout(value: float, label: str) -> None:
    """Reject a timeout that is not a finite positive number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ProtocolError(f"{label} must be a finite number")
    if float(value) <= 0.0:
        raise ProtocolError(f"{label} must be positive")


def _positive_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value > 0
