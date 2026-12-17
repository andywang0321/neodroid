"""Frozen hardware interfaces for the real station (M1).

The station talks to the arm, cameras, and gripper only through these
protocols.  The franky and ZED implementations live behind them, so the
session, the manifest, and the tests never import a hardware SDK.

Expected failures are values (:class:`HardwareFault`), never exceptions, in
the same style as the M0 mock.  A backend may raise only for bugs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Tuple

import numpy as np

DOF = 7
CARTESIAN_DOF = 6

#: Allowed :class:`HardwareFault` kinds.  The station maps them to wire errors.
FAULT_KINDS = ("connection", "reflex", "command", "camera", "timeout", "unsupported")


@dataclass(frozen=True)
class HardwareFault:
    """An expected hardware failure that the session must report or recover from."""

    kind: str
    message: str

    def __post_init__(self) -> None:
        if self.kind not in FAULT_KINDS:
            raise ValueError(f"unknown hardware fault kind {self.kind!r}")


@dataclass(frozen=True)
class ImpedanceGains:
    """DROID's joint and Cartesian impedance gains (contract with `franky`)."""

    stiffness: Tuple[float, ...]
    damping: Tuple[float, ...]
    cartesian_stiffness: Tuple[float, ...]
    cartesian_damping: Tuple[float, ...]

    def problems(self) -> list[str]:
        """Every reason these gains cannot be used; empty means valid."""
        out: list[str] = []
        for name, values, size in (
            ("stiffness", self.stiffness, DOF),
            ("damping", self.damping, DOF),
            ("cartesian_stiffness", self.cartesian_stiffness, CARTESIAN_DOF),
            ("cartesian_damping", self.cartesian_damping, CARTESIAN_DOF),
        ):
            if len(values) != size:
                out.append(f"{name} must have {size} values, got {len(values)}")
            elif any(not np.isfinite(v) or v < 0 for v in values):
                out.append(f"{name} must be finite and non-negative")
        return out


@dataclass(frozen=True)
class Payload:
    """Desk end-effector load, recorded for provenance only (franky cannot set it)."""

    mass_kg: float
    com_m: Tuple[float, float, float]

    def problems(self) -> list[str]:
        out = []
        if not np.isfinite(self.mass_kg) or self.mass_kg < 0:
            out.append("mass_kg must be finite and non-negative")
        if len(self.com_m) != 3 or any(not np.isfinite(v) for v in self.com_m):
            out.append("com_m must be three finite numbers")
        return out


@dataclass(frozen=True)
class CollisionThresholds:
    """DROID's collision behaviour (Nm, N); all values are per-joint/per-axis."""

    lower_torque: Tuple[float, ...]
    upper_torque: Tuple[float, ...]
    lower_force: Tuple[float, ...]
    upper_force: Tuple[float, ...]

    def problems(self) -> list[str]:
        out = []
        for name, values, size in (
            ("lower_torque", self.lower_torque, DOF),
            ("upper_torque", self.upper_torque, DOF),
            ("lower_force", self.lower_force, CARTESIAN_DOF),
            ("upper_force", self.upper_force, CARTESIAN_DOF),
        ):
            if len(values) != size:
                out.append(f"{name} must have {size} values, got {len(values)}")
            elif any(not np.isfinite(v) for v in values):
                out.append(f"{name} must be finite")
        return out


@dataclass(frozen=True)
class ArmState:
    """One read of the arm: joint state, timestamp, and any hardware error."""

    q: np.ndarray
    dq: np.ndarray
    t_state_ns: int
    error_code: int
    error_message: str | None = None

    def problems(self) -> list[str]:
        out = []
        for name, values in (("q", self.q), ("dq", self.dq)):
            if np.shape(values) != (DOF,):
                out.append(f"{name} must have shape ({DOF},), got {np.shape(values)}")
            elif not np.all(np.isfinite(values)):
                out.append(f"{name} must be finite")
        return out


@dataclass(frozen=True)
class CameraFrame:
    """One RGB8 image and the time it was captured (monotonic ns)."""

    rgb: np.ndarray
    t_capture_ns: int


class ArmPort(Protocol):
    """The arm boundary the station owns; see `docs/architecture.md`."""

    def connect(self) -> HardwareFault | None: ...

    def close(self) -> None: ...

    def read(self) -> ArmState | HardwareFault: ...

    def jacobian(self, q: np.ndarray) -> np.ndarray | HardwareFault:
        """The 6x7 base-frame zero Jacobian at the flange for joints ``q``: ``[linear; angular]``."""
        ...

    def recover(self) -> HardwareFault | None: ...

    def set_collision_behavior(self, thresholds: CollisionThresholds) -> HardwareFault | None: ...

    def move_to(self, q: np.ndarray, relative_dynamics: float) -> HardwareFault | None: ...

    def start_impedance(self, gains: ImpedanceGains) -> HardwareFault | None: ...

    def set_target(self, q_d: np.ndarray) -> HardwareFault | None: ...

    def stop_impedance(self) -> HardwareFault | None: ...


class CameraPort(Protocol):
    """One RGB8 stream; ``read`` returns the freshest frame.

    ``read_full`` returns the native (record-resolution) frame the recorder
    writes, not the downscaled policy stream.
    ``pause`` stops grabbing while keeping the SDK open (best effort);
    ``resume`` restarts grabbing before the next session. Both are idempotent.
    """

    def open(self) -> HardwareFault | None: ...

    def read(self) -> CameraFrame | HardwareFault: ...

    def read_full(self) -> CameraFrame | HardwareFault: ...

    def pause(self) -> None: ...

    def resume(self) -> None: ...

    def close(self) -> None: ...


class GripperPort(Protocol):
    """The gripper boundary; 0 = open, 1 = closed."""

    def connect(self) -> HardwareFault | None: ...

    def read(self) -> float | HardwareFault: ...

    def command(self, position: float) -> HardwareFault | None: ...

    def close(self) -> None: ...
