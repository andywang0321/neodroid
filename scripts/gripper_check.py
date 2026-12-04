#!/usr/bin/env python3
"""Robotiq 2F-85 hardware acceptance check for the real `artoo` station.

Drives the gripper directly through the M3 backend -- no robot arm needed. It
connects, runs open/close cycles, prints one JSON object with the connect result
and every normalized reading, and exits 0 only if the cycles track their
commands. Run on `bb8`, e-stop in hand, workspace clear around the fingers.

    .venv/bin/python scripts/gripper_check.py --yes
    .venv/bin/python scripts/gripper_check.py --yes --com-port /dev/ttyUSB0 --device-id 9
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Optional

from artoo.hardware.contract import HardwareFault
from artoo.hardware.robotiq_gripper import RobotiqGripper

SETTLE_S = 1.0
POSITION_TOLERANCE = 0.25


def _report(ok: bool, **values: Any) -> int:
    print(json.dumps({"ok": ok, **values}, indent=2, sort_keys=True))
    return 0 if ok else 1


def _fault_message(what: str, fault: HardwareFault) -> str:
    return f"{what}: {fault.kind}: {fault.message}"


def _reading(gripper: RobotiqGripper, what: str) -> float:
    # ``read`` is the cached 15 Hz value; the check must poll the current
    # Modbus position after the settle delay or it reports the pre-move state.
    reading = gripper.read_fresh()
    if isinstance(reading, HardwareFault):
        raise RuntimeError(_fault_message(what, reading))
    return reading


def _sample(gripper: RobotiqGripper, command: float, label: str, cycle: int) -> dict[str, Any]:
    fault = gripper.command(command)
    if fault is not None:
        raise RuntimeError(_fault_message(label, fault))
    time.sleep(SETTLE_S)
    return {"cycle": cycle, "command": command, "reading": _reading(gripper, label)}


def _cycles(gripper: RobotiqGripper, cycles: int) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for cycle in range(cycles):
        samples.append(_sample(gripper, 0.0, "open", cycle))
        samples.append(_sample(gripper, 1.0, "close", cycle))
    return samples


def _checks(samples: list[dict[str, Any]]) -> dict[str, bool]:
    opens = [sample["reading"] for sample in samples if sample["command"] == 0.0]
    closes = [sample["reading"] for sample in samples if sample["command"] == 1.0]
    readings = [sample["reading"] for sample in samples]
    return {
        "open": bool(opens) and max(opens) <= POSITION_TOLERANCE,
        "close": bool(closes) and min(closes) >= 1.0 - POSITION_TOLERANCE,
        "travel": bool(readings) and max(readings) - min(readings) >= 0.5,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Robotiq 2F-85 hardware acceptance check")
    parser.add_argument("--device-id", type=int, default=9, help="Robotiq Modbus device id")
    parser.add_argument("--com-port", default=None, help="/dev/ttyUSB0; omit to auto-detect")
    parser.add_argument("--speed", type=int, default=150, help="0..255, higher = faster")
    parser.add_argument("--force", type=int, default=100, help="0..255, higher = harder")
    parser.add_argument("--cycles", type=int, default=3, help="open/close cycles")
    parser.add_argument("--yes", action="store_true", help="skip the safety confirmation")
    args = parser.parse_args(argv)

    if not args.yes:
        print("Workspace clear around the gripper, nothing grasped, e-stop in hand.")
        if input("Type YES to move the gripper: ").strip() != "YES":
            return _report(False, error="operator did not confirm")

    settings = {
        "device_id": args.device_id,
        "com_port": args.com_port,
        "speed": args.speed,
        "force": args.force,
    }
    gripper = RobotiqGripper(**settings)
    try:
        fault = gripper.connect()
        if fault is not None:
            return _report(False, connect={"kind": fault.kind, "message": fault.message})
        samples = _cycles(gripper, args.cycles)
    except RuntimeError as exc:
        return _report(False, error=str(exc), settings=settings)
    finally:
        gripper.close()

    checks = _checks(samples)
    return _report(
        all(checks.values()),
        settings=settings,
        tolerance=POSITION_TOLERANCE,
        checks=checks,
        cycles=samples,
    )


if __name__ == "__main__":
    sys.exit(main())
