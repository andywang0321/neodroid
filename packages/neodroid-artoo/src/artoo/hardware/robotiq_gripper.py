"""The Robotiq 2F-85 gripper behind the frozen :class:`GripperPort`.

``pyrobotiqgripper`` (v3.x API) is imported lazily inside
:meth:`RobotiqGripper.connect`, so importing this module works on the dev machine
where the package is not installed; a missing SDK is a ``connection`` fault, not
a traceback. The Robotiq reports position as 0..255 bits with 0 = fully open and
255 = fully closed; DROID's wire ``observation/gripper_position`` is the same
convention normalized to ``[0, 1]``, so ``bits / 255`` maps directly.

Expected hardware failures are :class:`HardwareFault` values, never exceptions,
as required by ``artoo.hardware.contract``.
"""

from __future__ import annotations

import math
from typing import Any

from artoo.hardware.contract import HardwareFault

BITS_MAX = 255
OPEN = 0.0
CLOSED = 1.0
INSTALL_HINT = "install it with `uv pip install --python .venv/bin/python pyrobotiqgripper`"


def bits_from_position(position: float) -> int:
    """Map a normalized opening in ``[0, 1]`` to Robotiq bits, clamping."""
    clamped = min(max(float(position), OPEN), CLOSED)
    return round(BITS_MAX * clamped)


def position_from_bits(bits: int) -> float:
    """Map Robotiq bits to a normalized opening in ``[0, 1]``, clamping."""
    return min(max(int(bits) / BITS_MAX, OPEN), CLOSED)


class RobotiqGripper:
    """The ``GripperPort`` implementation that owns a real Robotiq 2F-85."""

    def __init__(
        self,
        device_id: int = 9,
        com_port: str | None = None,
        speed: int = 150,
        force: int = 100,
    ) -> None:
        self._device_id = device_id
        self._com_port = com_port
        self._speed = speed
        self._force = force
        self._driver: Any = None
        self._last_command: float | None = None

    def connect(self) -> HardwareFault | None:
        """Import the SDK, then connect and activate the gripper; idempotent."""
        if self._driver is not None:
            return None
        try:
            from pyrobotiqgripper import RobotiqGripper as Driver
        except ImportError as exc:
            return HardwareFault(
                kind="connection", message=f"pyrobotiqgripper is not installed ({exc}); {INSTALL_HINT}"
            )
        try:
            driver = Driver(**_driver_kwargs(self._device_id, self._com_port))
            driver.connect()
            driver.activate()
        except Exception as exc:
            return HardwareFault(kind="connection", message=f"cannot connect to the Robotiq gripper: {exc}")
        self._driver = driver
        self._last_command = None
        return None

    def read(self) -> float | HardwareFault:
        """Return the cached normalized position (one Modbus read per move)."""
        return self._read(refresh=False)

    def read_fresh(self) -> float | HardwareFault:
        """Read the current position over Modbus; used by the acceptance check."""
        return self._read(refresh=True)

    def _read(self, refresh: bool) -> float | HardwareFault:
        if self._driver is None:
            return HardwareFault(kind="connection", message="read called before connect")
        try:
            bits = self._driver.position(refreshStatus=refresh)
            if bits is None:
                bits = bits_from_position(self._last_command if self._last_command is not None else OPEN)
            return position_from_bits(bits)
        except Exception as exc:
            return HardwareFault(kind="command", message=f"cannot read the Robotiq position: {exc}")

    def command(self, position: float) -> HardwareFault | None:
        """Move to ``position`` in ``[0, 1]`` (0 = open); non-blocking."""
        if self._driver is None:
            return HardwareFault(kind="connection", message="command called before connect")
        if not math.isfinite(position):
            return HardwareFault(kind="command", message="gripper command must be finite")
        clamped = min(max(float(position), OPEN), CLOSED)
        try:
            self._driver.move(position=bits_from_position(clamped), speed=self._speed, force=self._force, wait=False)
        except Exception as exc:
            return HardwareFault(kind="command", message=f"cannot move the Robotiq gripper: {exc}")
        self._last_command = clamped
        return None

    def close(self) -> None:
        """Disconnect idempotently; cleanup failures are swallowed."""
        driver, self._driver = self._driver, None
        if driver is None:
            return
        try:
            driver.disconnect()
        except Exception:
            return


def _driver_kwargs(device_id: int, com_port: str | None) -> dict[str, Any]:
    """The v3.x constructor takes ``com_port`` only when one is pinned."""
    kwargs: dict[str, Any] = {"device_id": device_id}
    if com_port is not None:
        kwargs["com_port"] = com_port
    return kwargs
