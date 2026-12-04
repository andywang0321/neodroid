#!/usr/bin/env python3
"""End-to-end smoke check for the real `artoo` station (M1 acceptance, part 2).

Starts the station from an ``artoo.toml``, drives it with the unchanged M0
client, and checks the parts a direct arm check cannot see: the shared session,
two consecutive resets (the second one switches motion types), two live camera
streams, ``spec`` telemetry, and a clean SIGTERM exit.

    .venv/bin/python scripts/station_smoke.py --config artoo.toml --yes
    .venv/bin/python scripts/station_smoke.py --fake --yes   # dev machine
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from artoo import droid
from artoo.config import load_config

SETTLE_S = 0.5
PORT_TIMEOUT_S = 30.0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_port(port: int, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + PORT_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"station exited early with {process.returncode}")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)
    raise RuntimeError(f"station did not open port {port} within {PORT_TIMEOUT_S} s")


def _fake_config(path: Path, port: int) -> None:
    path.write_text(
        "\n".join(
            [
                "[server]",
                'host = "127.0.0.1"',
                f"port = {port}",
                "rate_hz = 15.0",
                "action_timeout_s = 2.0",
                "",
                "[robot]",
                'backend = "fake"',
                'ip = "172.16.0.2"',
                "",
                "[cameras]",
                '"observation/wrist_image_left" = { backend = "fake", serial = 0, width = 320, height = 180 }',
                '"observation/exterior_image_1_left" = { backend = "fake", serial = 0, width = 320, height = 180 }',
                "",
            ]
        )
    )


def _check(port: int) -> dict[str, Any]:
    from threepio import Robot

    with Robot(host="127.0.0.1", port=port, rate=15.0, timeout=30.0) as robot:
        first = robot.reset()
        q0 = first["observation/joint_position"]
        reset_distance = float(max(abs(q - reset) for q, reset in zip(q0, droid.RESET_JOINTS)))
        for _ in range(10):
            held = robot.step([0.0] * 8)
        second = robot.reset()  # switches the motion type again: the real reset path
        for _ in range(10):
            robot.step([0.0] * 8)
        spec = robot.spec()
        cams = {key: second[key] for key in robot.manifest.cameras}
        shapes = {key: list(frame.shape) for key, frame in cams.items()}
        fresh = all(cams[key].tobytes() != held[key].tobytes() for key in cams)
    return {
        "reset_distance_rad": reset_distance,
        "second_reset_tick": int(second["neodroid/tick"]),
        "cameras": shapes,
        "frames_changed": fresh,
        "spec": {
            "achieved_rate_hz": spec.get("achieved_rate_hz"),
            "n_ticks": spec.get("n_ticks"),
            "tick_jitter_ms": spec.get("tick_jitter_ms"),
            "late_actions": spec.get("late_actions"),
        },
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="end-to-end station smoke check (run on bb8)")
    parser.add_argument("--config", type=Path, help="artoo.toml; required unless --fake")
    parser.add_argument("--fake", action="store_true", help="generate a fake-backend config (dev machine)")
    parser.add_argument("--yes", action="store_true", help="skip the safety confirmation")
    args = parser.parse_args(argv)
    if not args.fake and args.config is None:
        parser.error("--config is required unless --fake is given")

    if not args.yes:
        print("E-stop in hand, workspace clear, FCI active, no other client.")
        if input("Type YES to reset the arm twice: ").strip() != "YES":
            print(json.dumps({"ok": False, "error": "operator did not confirm"}))
            return 1

    temp: Optional[tempfile.TemporaryDirectory] = None
    if args.fake:
        temp = tempfile.TemporaryDirectory()
        port = _free_port()
        config_path = Path(temp.name) / "artoo.toml"
        _fake_config(config_path, port)
    else:
        assert args.config is not None
        loaded = load_config(args.config)
        if loaded.config is None or loaded.problems:
            print(json.dumps({"ok": False, "problems": list(loaded.problems)}))
            return 2
        config_path = args.config
        port = loaded.config.server.port

    print(f"artoo smoke: starting the station from {config_path}", file=sys.stderr)
    process = subprocess.Popen(
        [sys.executable, "-m", "artoo.cli", "--config", str(config_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_port(port, process)
        print(f"artoo smoke: station listening on {port}; running client checks", file=sys.stderr)
        time.sleep(SETTLE_S)
        result = _check(port)
    except Exception as exc:  # expected failures are reported, not traced
        process.terminate()
        out, err = process.communicate(timeout=10)
        print(json.dumps({"ok": False, "error": str(exc), "stderr": err[-2000:]}))
        return 1
    process.terminate()
    out, err = process.communicate(timeout=10)
    if temp is not None:
        temp.cleanup()

    checks = {
        "reset": result["reset_distance_rad"] <= 0.05,
        "second_reset": result["second_reset_tick"] == 0,
        "cameras": all(shape == [180, 320, 3] for shape in result["cameras"].values()),
        "fresh_frames": result["frames_changed"],
        "rate": abs(float(result["spec"]["achieved_rate_hz"] or 0.0) - 15.0) <= 0.3,
        "clean_exit": process.returncode == 0,
    }
    return _report(process.returncode, out, err, checks, result)


def _report(returncode: int, out: str, err: str, checks: dict[str, bool], result: dict[str, Any]) -> int:
    if process_output_is_protocol(out):
        checks["stdout_clean"] = False
    print(
        json.dumps(
            {
                "ok": all(checks.values()),
                "checks": checks,
                **result,
                "exit_code": returncode,
                "stderr_tail": err[-1000:],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if all(checks.values()) else 1


def process_output_is_protocol(out: str) -> bool:
    """The station must never print protocol data on stdout (logs go to stderr)."""
    return any(line.strip().startswith("{") for line in out.splitlines())


if __name__ == "__main__":
    sys.exit(main())
