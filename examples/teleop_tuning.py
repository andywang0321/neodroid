"""Live tuning for the SpaceMouse teleop helper: Tuning, a profile and a loopback page.

A loopback-only HTML page (``--tune-port``) edits the client-side mapping the
operator loop reads each tick: which device axis feeds each action component,
its sign, the deadband and the linear/angular gains. It never talks to the
station; only the next ``step``'s action vector changes.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

AXIS_NAMES = ("x", "y", "z", "rx", "ry", "rz")
DEVICE_AXES = ("x", "y", "z", "roll", "pitch", "yaw")
DEFAULT_SOURCES = (0, 1, 2, 3, 4, 5)
DEFAULT_SIGNS = (1, 1, 1, 1, 1, 1)
MAX_GAIN = 1.0


@dataclass(frozen=True)
class Tuning:
    """One live-editable mapping from the six device axes to the six action components."""

    sources: tuple[int, ...] = DEFAULT_SOURCES
    signs: tuple[int, ...] = DEFAULT_SIGNS
    deadband: float = 0.05
    linear_gain: float = 1.0
    angular_gain: float = 1.0

    def apply(self, state: Any) -> list[float]:
        """The six action components for one sample (gains applied per triple)."""
        raw = tuple(float(getattr(state, name, 0.0) or 0.0) for name in DEVICE_AXES)
        out: list[float] = []
        for index, (source, sign) in enumerate(zip(self.sources, self.signs)):
            value = raw[source] if math.isfinite(raw[source]) else 0.0
            value = max(-1.0, min(1.0, value * sign))
            if abs(value) <= self.deadband:
                value = 0.0
            gain = self.linear_gain if index < 3 else self.angular_gain
            out.append(max(-1.0, min(1.0, value * gain)))
        return out

    def to_dict(self) -> dict[str, Any]:
        """A JSON-ready dict; also the tuner page's POST body shape."""
        return {
            "sources": list(self.sources),
            "signs": list(self.signs),
            "deadband": self.deadband,
            "linear_gain": self.linear_gain,
            "angular_gain": self.angular_gain,
        }

    @classmethod
    def from_dict(cls, data: object) -> Tuning:
        """Validate a dict; raise ``ValueError`` when a field is missing or out of range."""
        if not isinstance(data, Mapping):
            raise ValueError("tuning must be a JSON object")
        sources = tuple(_choice(v, "sources", 0, 5) for v in _six(data.get("sources", DEFAULT_SOURCES), "sources"))
        signs = tuple(_choice(v, "signs", -1, 1) for v in _six(data.get("signs", DEFAULT_SIGNS), "signs"))
        return cls(
            sources=sources,
            signs=signs,
            deadband=_number(data.get("deadband", 0.05), "deadband", 0.0, 0.5),
            linear_gain=_number(data.get("linear_gain", 1.0), "linear_gain", 0.05, MAX_GAIN),
            angular_gain=_number(data.get("angular_gain", 1.0), "angular_gain", 0.05, MAX_GAIN),
        )


def tuning_from_options(options: Any) -> Tuning:
    """The starting tuning from the CLI options (``--deadband``, ``--invert``)."""
    signs = tuple(-1 if name in options.invert else 1 for name in AXIS_NAMES)
    return Tuning(signs=signs, deadband=float(options.deadband))


class TuneBox:
    """The tuning the loop reads each tick; the HTTP thread replaces the whole value."""

    def __init__(self, tuning: Tuning) -> None:
        self._tuning = tuning

    def get(self) -> Tuning:
        """The current tuning."""
        return self._tuning

    def set(self, tuning: Tuning) -> None:
        """Replace the tuning (the next tick uses it)."""
        self._tuning = tuning


def load_profile(path: str | Path) -> Tuning | None:
    """Read a tuning profile; ``None`` when the file is absent or invalid."""
    try:
        return Tuning.from_dict(json.loads(Path(path).read_text()))
    except (OSError, ValueError):
        return None


def save_profile(path: str | Path, tuning: Tuning) -> None:
    """Write a tuning profile (creating its parent directory)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(tuning.to_dict(), indent=2) + "\n")


class TuneHandler(BaseHTTPRequestHandler):
    """``GET /`` the page, ``GET /api/state`` the live axes, ``POST /api/tuning`` apply."""

    box: TuneBox
    raw: Callable[[], Any] | None = None
    profile: str | None = None

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/state":
            self._json({"tuning": self.box.get().to_dict(), "raw": self._raw(), "device_axes": list(DEVICE_AXES)})
        else:
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if urlsplit(self.path).path != "/api/tuning":
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            tuning = Tuning.from_dict(json.loads(self.rfile.read(length) or b"{}"))
        except (ValueError, TypeError) as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        self.box.set(tuning)
        if self.profile:
            try:
                save_profile(self.profile, tuning)
            except OSError as exc:
                self._json({"error": f"saved in memory, profile write failed: {exc}"}, HTTPStatus.BAD_REQUEST)
                return
        self._json({"tuning": tuning.to_dict()})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - base class signature
        """Keep per-request access logs off the teleop terminal."""

    def _raw(self) -> dict[str, float]:
        state = self.raw() if self.raw is not None else None
        return {name: round(float(getattr(state, name, 0.0) or 0.0), 3) for name in DEVICE_AXES}

    def _json(self, payload: Mapping[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


class TuneServer(ThreadingHTTPServer):
    """The loopback HTTP server; daemon threads so shutdown never hangs."""

    daemon_threads = True
    allow_reuse_address = True


def serve(
    box: TuneBox,
    port: int = 8765,
    *,
    raw: Callable[[], Any] | None = None,
    profile: str | None = None,
    host: str = "127.0.0.1",
) -> TuneServer:
    """Start the page on a daemon thread; returns the server (call ``shutdown``)."""
    raw_attr = staticmethod(raw) if raw is not None else None
    handler = type("BoundTuneHandler", (TuneHandler,), {"box": box, "raw": raw_attr, "profile": profile})
    server = TuneServer((host, port), handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.2}, name="teleop-tune", daemon=True
    ).start()
    return server


def _six(values: object, name: str) -> tuple[Any, ...]:
    if not isinstance(values, (list, tuple)) or len(values) != 6:
        raise ValueError(f"{name} must be six values")
    return tuple(values)


def _choice(value: object, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) != int(value):
        raise ValueError(f"{name} values must be integers in [{low}, {high}]")
    number = int(value)
    if not low <= number <= high:
        raise ValueError(f"{name} values must be integers in [{low}, {high}]")
    return number


def _number(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{name} must be between {low:g} and {high:g}")
    return number


PAGE = Path(__file__).with_name("teleop_tuning.html").read_text(encoding="utf-8")
