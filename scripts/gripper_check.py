#!/usr/bin/env python3
"""Robotiq 2F-85 hardware acceptance check for the real `artoo` station.

Drives the gripper directly through the M3 backend -- no robot arm needed. It
connects, runs open/close cycles, prints one JSON object with the connect result
and every normalized reading, and exits 0 only if the cycles track their
commands. Run on `bb8`, e-stop in hand, workspace clear around the fingers.

    .venv/bin/python scripts/gripper_check.py --yes
    .venv/bin/python scripts/gripper_check.py --yes --config artoo.toml
    .venv/bin/python scripts/gripper_check.py --yes --com-port /dev/ttyUSB0 --device-id 9
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Optional

from artoo.config import load_config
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


def _settings(args: argparse.Namespace) -> tuple[dict[str, Any], Optional[str]]:
    """Resolve the gripper settings from ``--config`` and explicit overrides."""
    settings: dict[str, Any] = {"device_id": 9, "com_port": None, "speed": 150, "force": 100}
    if args.config is not None:
        loaded = load_config(args.config)
        if loaded.problems or loaded.config is None:
            return settings, f"invalid config {args.config}: {'; '.join(loaded.problems)}"
        gripper = loaded.config.gripper
        if gripper.backend != "robotiq":
            return settings, f"gripper.backend is {gripper.backend!r}; set it to 'robotiq'"
        settings.update(
            device_id=gripper.device_id,
            com_port=gripper.com_port,
            speed=gripper.speed,
            force=gripper.force,
        )
    for key in ("device_id", "com_port", "speed", "force"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    return settings, None


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Robotiq 2F-85 hardware acceptance check")
    parser.add_argument("--config", default=None, help="artoo.toml; use its [gripper] settings")
    parser.add_argument("--device-id", type=int, default=None, help="override the Modbus device id")
    parser.add_argument("--com-port", default=None, help="override the serial path")
    parser.add_argument("--speed", type=int, default=None, help="override 0..255 speed")
    parser.add_argument("--force", type=int, default=None, help="override 0..255 force")
    parser.add_argument("--cycles", type=int, default=3, help="open/close cycles")
    parser.add_argument("--yes", action="store_true", help="skip the safety confirmation")
    args = parser.parse_args(argv)

    if not args.yes:
        print("Workspace clear around the gripper, nothing grasped, e-stop in hand.")
        if input("Type YES to move the gripper: ").strip() != "YES":
            return _report(False, error="operator did not confirm")

    settings, problem = _settings(args)
    if problem is not None:
        return _report(False, error=problem, settings=settings)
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
