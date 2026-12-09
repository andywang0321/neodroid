"""Deterministic mock arm (contract §6) and synthetic cameras.

The module is pure: no clock, no randomness, no I/O. The same tick and the same
action sequence always produce the same state and the same images.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

JOINT_COUNT = 7
ACTION_SIZE = 8

# DROID's reset pose: the mock arm starts where the real station starts.
RESET_POSE = (0.0, -math.pi / 5, 0.0, -4 * math.pi / 5, 0.0, 3 * math.pi / 5, 0.0)

# Franka Panda joint limits, used by the contract §6 ``clip``.
JOINT_LIMITS = (
    (-2.8973, 2.8973),
    (-1.7628, 1.7628),
    (-2.8973, 2.8973),
    (-3.0718, -0.0698),
    (-2.8973, 2.8973),
    (-0.0175, 3.7525),
    (-2.8973, 2.8973),
)
GRIPPER_RANGE = (0.0, 1.0)

VELOCITY_SCALE = 0.2
PLANT_GAIN = 0.35

CAMERA_KEYS = (
    "observation/wrist_image_left",
    "observation/exterior_image_1_left",
)
_BACKGROUND = (18, 22, 30)
_BAR_COLORS = ((230, 70, 60), (60, 170, 230))
_BAR_WIDTH_PX = 24
_BAR_STEP_PX = 7
_ROW_LINE_COLOR = (200, 200, 200)
_ROW_STEP_PX = 3


class MockArm:
    """First-order mock plant driven by DROID's normalized velocity actions."""

    def __init__(self) -> None:
        self.q: list[float] = []
        self.target: list[float] = []
        self.gripper = 0.0
        self.normalizations = 0
        self._previous_q: list[float] = []
        self.reset()

    def reset(self) -> None:
        """Return to the DROID reset pose and clear the session counters."""
        self.q = list(RESET_POSE)
        self.target = list(RESET_POSE)
        self.gripper = 0.0
        self.normalizations = 0
        self._previous_q = list(RESET_POSE)

    def apply(self, action: Sequence[float]) -> None:
        """Apply contract §6: normalize, clip the target, relax one plant step."""
        velocities = [float(value) for value in action[:JOINT_COUNT]]
        velocities = self._normalize(velocities)
        self.target = [
            _clip(position + VELOCITY_SCALE * velocity, limit)
            for position, velocity, limit in zip(self.q, velocities, JOINT_LIMITS)
        ]
        self.gripper = _clip(float(action[JOINT_COUNT]), GRIPPER_RANGE)
        self.step_toward_target()

    def step_toward_target(self) -> None:
        """Advance the first-order plant one tick toward the last target."""
        self._previous_q = list(self.q)
        self.q = [position + PLANT_GAIN * (target - position) for position, target in zip(self.q, self.target)]

    def observe(self) -> dict[str, list[float]]:
        """The numeric observation keys of contract §5, in manifest order."""
        velocity = [position - previous for position, previous in zip(self.q, self._previous_q)]
        return {
            "observation/joint_position": list(self.q),
            "observation/joint_velocity": velocity,
            "observation/gripper_position": [self.gripper],
            "observation/joint_target": list(self.q),
        }

    def _normalize(self, velocities: list[float]) -> list[float]:
        largest = max(abs(value) for value in velocities)
        if largest <= 1.0:
            return velocities
        self.normalizations += 1
        return [value / largest for value in velocities]


def parse_action(action: object) -> tuple[tuple[float, ...] | None, str | None]:
    """Parse one step action; ``(None, None)`` is hold and ``(None, problem)`` is invalid."""
    if action is None:
        return None, None
    if not isinstance(action, (list, tuple)):
        return None, "action must be a list of numbers"
    if len(action) != ACTION_SIZE:
        return None, f"action must have {ACTION_SIZE} values, got {len(action)}"
    values: list[float] = []
    for value in action:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, "action values must be numbers"
        if not math.isfinite(value):
            return None, "action values must be finite"
        values.append(float(value))
    return tuple(values), None


class SyntheticCameras:
    """Two deterministic moving-bar RGB streams; position depends only on the tick."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height

    def render(self, tick: int) -> dict[str, np.ndarray]:
        """Return one ``uint8`` (height, width, 3) image per camera key."""
        return {key: self._render_one(index, tick) for index, key in enumerate(CAMERA_KEYS)}

    def _render_one(self, index: int, tick: int) -> np.ndarray:
        image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        image[:, :] = _BACKGROUND
        _draw_bar(image, index, tick)
        image[(tick * _ROW_STEP_PX) % self.height, :, :] = _ROW_LINE_COLOR
        return image


def _draw_bar(image: np.ndarray, index: int, tick: int) -> None:
    color = _BAR_COLORS[index]
    left = (index * _BAR_STEP_PX + tick * _BAR_STEP_PX) % image.shape[1]
    right = left + _BAR_WIDTH_PX
    image[:, left:right] = color
    if right > image.shape[1]:
        image[:, : right - image.shape[1]] = color


def _clip(value: float, bounds: tuple[float, float]) -> float:
    low, high = bounds
    return min(max(value, low), high)
