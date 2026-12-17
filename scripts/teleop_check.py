#!/usr/bin/env python3
"""Hardware-only convention check for the Cartesian teleop Jacobian.

The one thing the dev machine cannot prove is that ``franky``'s
``robot.model.zero_jacobian(Frame.Flange, q, Affine(), Affine())`` is the
base-frame zero Jacobian at the flange origin with rows ``[linear; angular]``.
This script reads the current joint state, finite-differences
``robot.model.pose(Frame.Flange, q, Affine(), Affine())`` with respect to ``q``,
and compares the two 6x7 matrices. It never starts a motion: run it on the arm
host with the station stopped and the FCI free.

    .venv/bin/python scripts/teleop_check.py --ip 172.16.0.2

It prints one JSON object and exits 0 only if both blocks agree.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import numpy as np

EPS = 1e-6
TOLERANCE = 1e-3
DOF = 7


def _jacobian(raw: Any) -> np.ndarray:
    """The 6x7 Jacobian from franky's return value (6x7, 7x6 or column-major 42)."""
    matrix = np.asarray(raw, dtype=np.float64)
    if matrix.shape == (DOF, 6):
        return matrix.T
    if matrix.size == 42:
        return matrix.reshape((6, DOF), order="F")
    return matrix


def _pose(robot: Any, franky: Any, q: np.ndarray) -> np.ndarray:
    affine = robot.model.pose(franky.Frame.Flange, q, franky.Affine(), franky.Affine())
    return np.asarray(affine.matrix, dtype=np.float64)


def _skew_vector(skew: np.ndarray) -> np.ndarray:
    """The angular velocity vector of a small rotation matrix ``[w]x``."""
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64)


def _numerical_jacobian(robot: Any, franky: Any, q: np.ndarray, eps: float) -> np.ndarray:
    """Central-difference ``[dp/dq; omega]`` of the flange pose, in the base frame."""
    jacobian = np.zeros((6, DOF), dtype=np.float64)
    for index in range(DOF):
        step = np.zeros(DOF, dtype=np.float64)
        step[index] = eps
        plus = _pose(robot, franky, q + step)
        minus = _pose(robot, franky, q - step)
        jacobian[:3, index] = (plus[:3, 3] - minus[:3, 3]) / (2.0 * eps)
        skew = (plus[:3, :3] @ minus[:3, :3].T - np.eye(3)) / (2.0 * eps)
        jacobian[3:, index] = _skew_vector(skew)
    return jacobian


def _check(ip: str, eps: float) -> dict[str, Any]:
    import franky

    robot = franky.Robot(ip)
    try:
        q = np.asarray(robot.current_joint_state.position, dtype=np.float64)
        raw = robot.model.zero_jacobian(franky.Frame.Flange, q, franky.Affine(), franky.Affine())
        jacobian = _jacobian(raw)
        numerical = _numerical_jacobian(robot, franky, q, eps)
    finally:
        del robot
    if jacobian.shape != (6, DOF):
        return {"ok": False, "error": f"zero_jacobian returned shape {list(np.shape(raw))}", "q": q.tolist()}
    linear_error = float(np.max(np.abs(jacobian[:3] - numerical[:3])))
    angular_error = float(np.max(np.abs(jacobian[3:] - numerical[3:])))
    ok = linear_error < TOLERANCE and angular_error < TOLERANCE
    return {
        "ok": ok,
        "ip": ip,
        "q": [float(value) for value in q],
        "raw_shape": list(np.shape(raw)),
        "jacobian_shape": list(jacobian.shape),
        "linear_error": linear_error,
        "angular_error": angular_error,
        "tolerance": TOLERANCE,
        "call": "robot.model.zero_jacobian(Frame.Flange, q, Affine(), Affine())",
        "expected": "[linear; angular], base-frame zero Jacobian at the flange origin",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cartesian teleop Jacobian convention check (no motion)")
    parser.add_argument("--ip", default="172.16.0.2", help="FCI address")
    parser.add_argument("--eps", type=float, default=EPS, help="finite-difference step [rad]")
    args = parser.parse_args(argv)
    try:
        report = _check(args.ip, args.eps)
    except ImportError as exc:
        report = {"ok": False, "error": f"franky is not installed: {exc}"}
    except Exception as exc:  # a failed FCI connection is a report, not a traceback
        report = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
