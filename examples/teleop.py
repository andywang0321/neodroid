"""SpaceMouse teleoperation and episode recording for the neodroid station.

A SpaceMouse read at 15 Hz maps to the station's ``cartesian_velocity`` action
(linear xyz, angular xyz, gripper); either mouse button toggles the gripper on
the press edge and the keyboard starts, stops or redoes episodes. The pure
logic lives in ``teleop_core.py``. Run ``--help``; see ``docs/teleop.md``.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import select
import sys
import termios
import threading
import tty
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import teleop_core as core
from threepio import Robot, StationError, ThreepioError

POLL_INTERVAL_S = 0.005


class UsageError(Exception):
    """A setup or configuration problem the operator can fix (exit code 2)."""


class KeyReader:
    """Non-blocking single-key reads from a POSIX terminal (termios + select)."""

    def __init__(self, stream: Any = None) -> None:
        self._stream = sys.stdin if stream is None else stream
        self._fd = int(self._stream.fileno())
        self._saved: list[Any] | None = None

    def __enter__(self) -> KeyReader:
        if not self._stream.isatty():
            raise UsageError("stdin is not a terminal; run teleop.py in an interactive terminal")
        self._saved = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._saved is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
            self._saved = None

    def read(self) -> str:
        """Return every key currently waiting on stdin ('' when none)."""
        keys: list[str] = []
        while select.select([self._fd], [], [], 0.0)[0]:
            chunk = os.read(self._fd, 64)
            if not chunk:
                break
            keys.append(chunk.decode("utf-8", "ignore"))
        return "".join(keys)


class SpaceMouseReader:
    """Polls a pyspacemouse device in a daemon thread; ``latest()`` is the newest sample."""

    def __init__(self, device: Any, poll_interval_s: float = POLL_INTERVAL_S) -> None:
        self._device = device
        self._interval = poll_interval_s
        self._lock = threading.Lock()
        self._latest = core.DeviceState()
        self._error: BaseException | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, name="spacemouse-poll", daemon=True)

    def start(self) -> SpaceMouseReader:
        """Start the polling thread and return this reader."""
        self._thread.start()
        return self

    @property
    def error(self) -> BaseException | None:
        """The exception that ended the polling thread, if any."""
        with self._lock:
            return self._error

    def latest(self) -> core.DeviceState:
        """The most recent snapshot (all-zero before the first sample)."""
        with self._lock:
            return self._latest

    def close(self) -> None:
        """Stop the polling thread and close the device; safe to call twice."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        close = getattr(self._device, "close", None)
        if callable(close):
            close()

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                state = core.snapshot(self._device.read())
            except Exception as exc:  # the device failed; the loop reports ``error``
                with self._lock:
                    self._error = exc
                return
            with self._lock:
                self._latest = state
            self._stop.wait(self._interval)


def pick_device_path(paths: Sequence[str], read_descriptor: Callable[[str], bytes] | None = None) -> str | None:
    """Return the path whose HID report descriptor has the 6-axis Generic Desktop input.

    A 3Dconnexion Universal Receiver exposes several HID interfaces with the same
    VID/PID; ``pyspacemouse.open()``'s default ``device_index=0`` opens one that
    carries no axis data. Linux keeps each interface's report descriptor in
    sysfs, which tells them apart: the axes are Usage Page 1, Usage 8.
    """
    if read_descriptor is None:

        def read_descriptor(path: str) -> bytes:
            return Path(f"/sys/class/hidraw/{Path(path).name}/device/report_descriptor").read_bytes()

    for path in paths:
        try:
            raw = read_descriptor(path)
        except OSError:
            continue
        if b"\x05\x01\x09\x08" in raw:
            return path
    return None


def _fix_receiver_buttons(device: Any) -> Any:
    """Use the 2-button report map for a UniversalReceiver instead of its 15-button table.

    pyspacemouse's UniversalReceiver map indexes report 3 up to byte 4, but the
    receiver's report 3 is 2 data bits plus padding: pressing a button raised
    IndexError ("list index out of range"), which the helper took as a dead
    device and exited. The two buttons are bits 0 and 1 of byte 1.
    """
    info = getattr(device, "_info", None)
    if info is None or getattr(info, "name", None) != "UniversalReceiver" or not getattr(info, "button_specs", ()):
        return device
    spec = type(info.button_specs[0])
    device._info = dataclasses.replace(
        info,
        button_specs=(spec(channel=3, byte=1, bit=0), spec(channel=3, byte=1, bit=1)),
        button_names=("LEFT", "RIGHT"),
    )
    return device


def open_device(name: str | None = None, index: int | None = None, convention: str | None = None) -> Any:
    """Open a SpaceMouse; pyspacemouse is imported here so tests need no device."""
    try:
        import pyspacemouse
    except ImportError as exc:
        raise UsageError(
            "pyspacemouse is not installed; run `uv pip install --python .venv/bin/python pyspacemouse`"
        ) from exc
    try:
        axis = pyspacemouse.AxisConvention(convention) if convention else None
    except ValueError as exc:
        raise UsageError(f"unknown --axis-convention {convention!r}") from exc
    if name is None and index is None:
        try:
            paths = list(pyspacemouse.get_connected_devices_by_path())
        except Exception:
            paths = []
        path = pick_device_path(paths)
        if path is not None:
            try:
                return _fix_receiver_buttons(pyspacemouse.open_by_path(path, axis_convention=axis))
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                raise UsageError(f"could not open a SpaceMouse: {exc}") from exc
    kwargs: dict[str, Any] = {}
    if name is not None:
        kwargs["device"] = name
    if index is not None:
        kwargs["device_index"] = index
    if axis is not None:
        kwargs["axis_convention"] = axis
    try:
        return _fix_receiver_buttons(pyspacemouse.open(**kwargs))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise UsageError(f"could not open a SpaceMouse: {exc}") from exc


def _start_tuning(options: core.Options, reader: SpaceMouseReader) -> tuple[Any, Any]:
    """The tuning box, plus the loopback page server when --tune-port is set."""
    import teleop_tuning

    tuning = teleop_tuning.tuning_from_options(options)
    if options.tuning:
        loaded = teleop_tuning.load_profile(options.tuning)
        if loaded is not None:
            tuning = loaded
            print(f"[tune] loaded {options.tuning}")
    box = teleop_tuning.TuneBox(tuning)
    if not options.tune_port:
        return box, None
    server = teleop_tuning.serve(box, options.tune_port, raw=reader.latest, profile=options.tuning)
    print(f"[tune] http://127.0.0.1:{server.server_address[1]}/  mapping, signs, deadband, gains")
    return box, server


def wait_for_ready(robot: Any, say: Callable[[str], None] = print) -> None:
    """Wait for a warm station; from FAULT, retry the warm with a reset.

    ``wait_ready`` raises on a fault state without starting a warm retry; a
    ``reset`` is what acquires the station from FAULT (see docs/lifecycle.md).
    """
    try:
        robot.wait_ready()
    except StationError as exc:
        if exc.code != "hardware_fault":
            raise
        say(f"[fault] {exc}")
        say("[fault] retrying the warm-up via reset ...")
        robot.reset()


def prepare(robot: Any, options: core.Options) -> str:
    """Check the station supports teleop (and recording); return its cadence."""
    modes = robot.manifest.action_modes
    if core.ACTION_MODE not in modes:
        raise UsageError(
            f"the station does not advertise the {core.ACTION_MODE!r} action mode "
            f"(advertised: {sorted(modes)}); teleop needs the hardware station with server-side IK"
        )
    if options.dataset is not None:
        formats = list(robot.manifest.recording.formats)
        if not formats:
            raise UsageError("the station reports no recording capability (recording.formats is empty)")
        if options.format not in formats:
            raise UsageError(f"--format {options.format!r} is not available on the station; choose from {formats}")
    return str(robot.spec().get("cadence", "clock"))


def banner(options: core.Options, cadence: str) -> str:
    """The startup banner: connection, recording target and keys."""
    if options.dataset is None:
        target = "teleop only (no --dataset: nothing is recorded)"
    else:
        target = f"recording dataset {options.dataset!r} format {options.format}, task {options.task!r}"
    return "\n".join(
        [
            f"[connected] ws://{options.host}:{options.port}  rate {options.rate:g} Hz  cadence {cadence}",
            target,
            "keys: [space/enter] start/reset  [s] stop success  [f] stop failure  [r] redo  [q] quit",
        ]
    )


def run_loop(
    robot: Any,
    device: Any,
    options: core.Options,
    *,
    read_keys: Callable[[], str],
    pacer: core.Pacer,
    max_ticks: int | None = None,
    out: Callable[[str], None] = print,
    tuning: Callable[[], Any] | None = None,
) -> int:
    """Run the operator loop until quit, Ctrl-C or a fatal error; return the exit code."""
    controller = core.Operator(robot, options, say=out, tuning=tuning)
    ticks = 0
    out("[waiting] press space to reset the arm and start")
    try:
        while max_ticks is None or ticks < max_ticks:
            stop, code = _one_tick(controller, device, read_keys, out)
            if stop:
                return code
            ticks += 1
            pacer.wait()
    except KeyboardInterrupt:
        out("\n[exit] interrupted: discarding any in-progress episode")
    except ThreepioError as exc:
        out(f"[error] session failed: {exc}")
        return 1
    finally:
        controller.close()
    return 0


def _one_tick(
    controller: core.Operator,
    device: Any,
    read_keys: Callable[[], str],
    out: Callable[[str], None],
) -> tuple[bool, int]:
    """Handle this tick's keys and one station step; return (stop, exit code)."""
    for key in read_keys():
        if controller.on_key(key):
            out("[exit] quit requested")
            return True, 0
    error = getattr(device, "error", None)
    if error is not None:
        out(f"[error] SpaceMouse read failed: {error}")
        return True, 1
    controller.step_once(device.latest())
    return False, 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the operator program; return the process exit code (0 = clean quit)."""
    options = parse_args(argv)
    robot: Robot | None = None
    reader: SpaceMouseReader | None = None
    try:
        robot = Robot(host=options.host, port=options.port, rate=options.rate)
        wait_for_ready(robot)
        cadence = prepare(robot, options)
        print(banner(options, cadence))
        reader = SpaceMouseReader(open_device(options.device, options.device_index, options.axis_convention)).start()
        box, tune_server = _start_tuning(options, reader)
        try:
            with KeyReader() as keys:
                pacer = core.Pacer(options.rate, client_paced=cadence == "client")
                return run_loop(robot, reader, options, read_keys=keys.read, pacer=pacer, tuning=box.get)
        finally:
            if tune_server is not None:
                tune_server.shutdown()
    except UsageError as exc:
        print(f"teleop: {exc}", file=sys.stderr)
        return 2
    except ThreepioError as exc:
        print(f"teleop: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nteleop: interrupted", file=sys.stderr)
        return 0
    finally:
        if reader is not None:
            reader.close()
        if robot is not None:
            robot.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="teleop.py",
        description="SpaceMouse teleoperation and episode recording for a neodroid station.",
    )
    parser.add_argument("--host", default="10.42.0.1", help="station host (default: 10.42.0.1)")
    parser.add_argument("--port", type=int, default=9090, help="station port (default: 9090)")
    parser.add_argument("--rate", type=float, default=15.0, help="control rate in Hz (default: 15.0)")
    parser.add_argument("--dataset", default=None, help="record into this dataset; omit for teleop only")
    parser.add_argument("--task", default=None, help="task string for recorded episodes (required with --dataset)")
    parser.add_argument("--format", default=core.DEFAULT_FORMAT, help=f"format (default: {core.DEFAULT_FORMAT})")
    parser.add_argument("--device", default=None, help="pyspacemouse device name (default: first connected)")
    parser.add_argument("--device-index", type=int, default=None, help="index among identical SpaceMice")
    parser.add_argument("--deadband", type=float, default=0.05, help="per-axis deadband in [0, 1) (default: 0.05)")
    parser.add_argument("--invert", default="", help="comma list of axes to flip: x,y,z,rx,ry,rz")
    parser.add_argument("--no-gripper-toggle", action="store_true", help="mouse buttons do not toggle the gripper")
    parser.add_argument(
        "--axis-convention",
        default="ros",
        choices=("ros", "hid_z_up", "hid", "unity", "legacy"),
        help="SpaceMouse axis convention (default: ros = X forward, Y left, Z up)",
    )
    parser.add_argument("--tune-port", type=int, default=0, help="serve the tuning page on 127.0.0.1:PORT (0 = off)")
    parser.add_argument("--tuning", default=None, help="tuning profile JSON: loaded at startup, saved on each change")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> core.Options:
    """Parse the command line into ``Options`` (argparse exits with status 2 on bad input)."""
    parser = _parser()
    return _validated(parser, parser.parse_args(argv))


def _validated(parser: argparse.ArgumentParser, args: argparse.Namespace) -> core.Options:
    if not math.isfinite(args.rate) or args.rate <= 0.0:
        parser.error("--rate must be a positive number")
    if not math.isfinite(args.deadband) or not 0.0 <= args.deadband < 1.0:
        parser.error("--deadband must be in [0, 1)")
    if (args.dataset is None) != (args.task is None):
        parser.error("--dataset and --task must be given together")
    if args.dataset is not None and not (args.dataset and args.task):
        parser.error("--dataset and --task must be non-empty")
    if args.device_index is not None and args.device_index < 0:
        parser.error("--device-index must be >= 0")
    if not 0 <= args.tune_port <= 65535:
        parser.error("--tune-port must be in [0, 65535]")
    try:
        invert = core.parse_invert(args.invert)
    except ValueError as exc:
        parser.error(str(exc))
    return core.Options(
        host=args.host,
        port=args.port,
        rate=args.rate,
        dataset=args.dataset,
        task=args.task,
        format=args.format,
        device=args.device,
        device_index=args.device_index,
        deadband=args.deadband,
        invert=invert,
        gripper_toggle=not args.no_gripper_toggle,
        axis_convention=args.axis_convention,
        tune_port=args.tune_port,
        tuning=args.tuning,
    )


if __name__ == "__main__":
    raise SystemExit(main())
