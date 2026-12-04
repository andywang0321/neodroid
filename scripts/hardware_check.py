#!/usr/bin/env python3
"""M1 hardware acceptance check for the real `artoo` station. Run on `bb8`.

It exercises the arm and cameras directly through the frozen hardware ports:
connect, recover, collision behaviour, reset, a 15 Hz hold, a small step, and
two camera streams. It prints one JSON object and exits 0 only if every
acceptance bound in `docs/m1.md` passes.

    uv run python scripts/hardware_check.py --yes \
        --wrist-serial 12345678 --exterior-serial 87654321
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Optional

import numpy as np
from artoo import droid
from artoo.hardware.contract import (
    ArmPort,
    ArmState,
    CameraFrame,
    CameraPort,
    CollisionThresholds,
    HardwareFault,
    ImpedanceGains,
)

RATE_HZ = droid.CONTROL_HZ
PERIOD_S = 1.0 / RATE_HZ
RESET_TOLERANCE_RAD = 0.05
HOLD_SAG_TOLERANCE_RAD = 0.01
STEP_TOLERANCE_RAD = 0.01


def _report(ok: bool, **values: Any) -> int:
    print(json.dumps({"ok": ok, **values}, indent=2, sort_keys=True))
    return 0 if ok else 1


def _fault(result: Optional[HardwareFault], what: str) -> Optional[HardwareFault]:
    if result is not None:
        print(f"FAIL {what}: {result.kind}: {result.message}", file=sys.stderr)
    return result


def _gains() -> ImpedanceGains:
    return ImpedanceGains(
        stiffness=tuple(droid.KQ.tolist()),
        damping=tuple(droid.KQD.tolist()),
        cartesian_stiffness=tuple(np.diag(droid.KX).tolist()),
        cartesian_damping=tuple(np.diag(droid.KXD).tolist()),
    )


def _collision() -> CollisionThresholds:
    return CollisionThresholds(
        lower_torque=droid.COLLISION_TORQUE,
        upper_torque=droid.COLLISION_TORQUE,
        lower_force=droid.COLLISION_FORCE,
        upper_force=droid.COLLISION_FORCE,
    )


def _read(arm: ArmPort) -> ArmState:
    state = arm.read()
    if isinstance(state, HardwareFault):
        raise RuntimeError(f"state read failed: {state.message}")
    return state


def _pace(next_t: float) -> float:
    remaining = next_t - time.monotonic()
    if remaining > 0:
        time.sleep(remaining)
    return next_t + PERIOD_S


def _hold(arm: ArmPort, seconds: float) -> dict[str, Any]:
    """Command v=0 at 15 Hz and measure sag and cadence."""
    q0 = _read(arm).q.copy()
    samples: list[np.ndarray] = []
    stamps: list[float] = []
    next_t = time.monotonic()
    end = next_t + seconds
    while time.monotonic() < end:
        fault = _fault(arm.set_target(q0), "hold target")
        if fault is not None:
            raise RuntimeError(fault.message)
        samples.append(_read(arm).q.copy())
        stamps.append(time.monotonic())
        next_t = _pace(next_t)
    q = np.asarray(samples)
    periods = np.diff(np.asarray(stamps))
    return {
        "ticks": len(q),
        "sag_rad": float(np.max(np.abs(q[-1] - q[0]))),
        "rate_hz": float(1.0 / np.median(periods)),
        "jitter_ms": float(np.std(periods) * 1e3),
    }


def _step(arm: ArmPort, step_rad: float) -> dict[str, Any]:
    """Move joint 1 by `step_rad`, hold, return, and measure travel and residual."""
    q0 = _read(arm).q.copy()
    target = q0.copy()
    target[0] = np.clip(target[0] + step_rad, droid.JOINT_LIMITS[0, 0], droid.JOINT_LIMITS[0, 1])
    q_after_step = q0.copy()
    next_t = time.monotonic()
    for tick in range(int(2.0 * RATE_HZ)):
        goal = target if tick < RATE_HZ else q0
        fault = _fault(arm.set_target(goal), "step target")
        if fault is not None:
            raise RuntimeError(fault.message)
        state = _read(arm)
        if state.error_code != 0:
            raise RuntimeError(f"robot fault during step: {state.error_message}")
        if tick == RATE_HZ - 1:
            q_after_step = state.q.copy()
        next_t = _pace(next_t)
    q_end = _read(arm).q
    return {
        "step_rad": float(step_rad),
        "travel_rad": float(q_after_step[0] - q0[0]),
        "residual_rad": float(np.max(np.abs(q_end - q0))),
    }


def _camera(camera: CameraPort, label: str) -> dict[str, Any]:
    fault = _fault(camera.open(), f"{label} open")
    if fault is not None:
        raise RuntimeError(fault.message)
    try:
        frames: list[CameraFrame] = []
        for _ in range(15):
            frame = camera.read()
            if isinstance(frame, HardwareFault):
                raise RuntimeError(f"{label} read failed: {frame.message}")
            frames.append(frame)
            time.sleep(PERIOD_S)
    finally:
        camera.close()
    rgb = frames[-1].rgb
    stamps = np.asarray([f.t_capture_ns for f in frames])
    changes = sum(not np.array_equal(a.rgb, b.rgb) for a, b in zip(frames, frames[1:]))
    return {
        "shape": list(rgb.shape),
        "dtype": str(rgb.dtype),
        "frames": len(frames),
        "fresh_frames": changes,
        "fps": float(1.0 / np.median(np.diff(stamps) / 1e9)),
    }


def _cameras(wrist_serial: int, exterior_serial: int, fake: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if fake:
        from artoo.cameras.fake import FakeCamera

        out["wrist"] = _camera(FakeCamera(320, 180), "wrist")
        out["exterior"] = _camera(FakeCamera(320, 180), "exterior")
        return out
    if wrist_serial > 0 or exterior_serial > 0:
        from artoo.cameras.zed import ZedCamera

    if wrist_serial > 0:
        out["wrist"] = _camera(ZedCamera(wrist_serial, 320, 180), "wrist")
    if exterior_serial > 0:
        out["exterior"] = _camera(ZedCamera(exterior_serial, 320, 180), "exterior")
    return out


def _check_arm(ip: str, hold_s: float, step_rad: float, fake: bool) -> dict[str, Any]:
    if fake:
        from artoo.hardware.fake_arm import FakeArm

        arm: ArmPort = FakeArm()
    else:
        from artoo.hardware.franky_arm import FrankyArm

        print(f"artoo check: connecting to {ip}", file=sys.stderr)
        arm = FrankyArm(ip)
    try:
        _fault(arm.connect(), "connect")
        print("artoo check: connected; recovering and resetting to the DROID pose", file=sys.stderr)
        _fault(arm.recover(), "recover")
        _fault(arm.set_collision_behavior(_collision()), "collision behaviour")
        _fault(arm.move_to(droid.RESET_JOINTS, 0.1), "reset")
        state = _read(arm)
        reset_distance = float(np.max(np.abs(state.q - droid.RESET_JOINTS)))
        _fault(arm.start_impedance(_gains()), "start impedance")
        print(f"artoo check: holding {hold_s:g} s at 15 Hz", file=sys.stderr)
        hold = _hold(arm, hold_s)
        print(f"artoo check: stepping joint 1 by {step_rad:g} rad", file=sys.stderr)
        step = _step(arm, step_rad)
        _fault(arm.stop_impedance(), "stop impedance")
    finally:
        arm.close()
    return {"reset_distance_rad": reset_distance, "hold": hold, "step": step}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="M1 hardware acceptance check (run on bb8)")
    parser.add_argument("--ip", default="172.16.0.2", help="FCI address")
    parser.add_argument("--wrist-serial", type=int, default=0, help="wrist ZED serial (0 skips)")
    parser.add_argument("--exterior-serial", type=int, default=0, help="exterior ZED serial (0 skips)")
    parser.add_argument("--hold-seconds", type=float, default=5.0)
    parser.add_argument("--step-rad", type=float, default=0.02)
    parser.add_argument("--yes", action="store_true", help="skip the safety confirmation")
    parser.add_argument("--fake", action="store_true", help="use the deterministic fakes instead of hardware")
    args = parser.parse_args(argv)

    if not args.yes:
        print("E-stop in hand, workspace clear, FCI active, no other client.")
        if input("Type YES to move the arm: ").strip() != "YES":
            return _report(False, error="operator did not confirm")
    if not args.fake and (args.wrist_serial == 0 or args.exterior_serial == 0):
        print("WARNING: a camera serial is 0; that stream is skipped", file=sys.stderr)

    try:
        arm = _check_arm(args.ip, args.hold_seconds, args.step_rad, args.fake)
        print("artoo check: opening cameras", file=sys.stderr)
        cameras = _cameras(args.wrist_serial, args.exterior_serial, args.fake)
    except RuntimeError as exc:
        return _report(False, error=str(exc))

    hold, step = arm["hold"], arm["step"]
    step_rad = args.step_rad
    checks = {
        "reset": arm["reset_distance_rad"] <= RESET_TOLERANCE_RAD,
        "hold_sag": hold["sag_rad"] <= HOLD_SAG_TOLERANCE_RAD,
        "hold_rate": abs(hold["rate_hz"] - RATE_HZ) <= 0.2,
        "step_travel": abs(step["travel_rad"] - step_rad) <= STEP_TOLERANCE_RAD,
        "step_residual": step["residual_rad"] <= STEP_TOLERANCE_RAD,
        "cameras": all(
            cam["shape"] == [180, 320, 3] and cam["dtype"] == "uint8" and cam["fresh_frames"] >= 10
            for cam in cameras.values()
        ),
    }
    return _report(all(checks.values()), checks=checks, arm=arm, cameras=cameras)


if __name__ == "__main__":
    sys.exit(main())
