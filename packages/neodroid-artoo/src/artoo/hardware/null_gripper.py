"""The null gripper: echo the last commanded opening (0 = open), no actuation.

``NullGripper`` stores the clamped command and returns it from ``read``, so
the wire observation is exactly the value the client asked for. The real
gripper is ``robotiq_gripper``. Failures are values, never exceptions, as
required by the frozen ``artoo.hardware.contract``.
"""

from __future__ import annotations

import math

from artoo.hardware.contract import HardwareFault

CLOSED = 1.0
OPEN = 0.0


class NullGripper:
    """A no-op gripper that echoes the clamped last command."""

    def __init__(self) -> None:
        self.position = OPEN
        self.connected = False

    def connect(self) -> HardwareFault | None:
        """Mark the gripper connected; connecting twice is harmless."""
        self.connected = True
        return None

    def read(self) -> float | HardwareFault:
        """Return the last commanded opening in ``[0, 1]`` (0 = open)."""
        if not self.connected:
            return HardwareFault(kind="connection", message="read called before connect")
        return self.position

    def command(self, position: float) -> HardwareFault | None:
        """Store ``position`` clamped to ``[0, 1]`` after a finite check."""
        if not self.connected:
            return HardwareFault(kind="connection", message="command called before connect")
        if not math.isfinite(position):
            return HardwareFault(kind="command", message="gripper command must be finite")
        self.position = min(max(float(position), OPEN), CLOSED)
        return None

    def close(self) -> None:
        """Forget the connection; the last echoed position is kept for provenance."""
        self.connected = False
