"""One WebSocket session: handshake, requests, observations (contract §3–§9).

The session owns the clock and the cadence; the arm and cameras in ``sim`` stay
pure. Expected failures leave through :class:`SessionEnd` and become a wire
``error``, never a stack trace.
"""

from __future__ import annotations

import asyncio
import statistics
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from neodroid_protocol import (
    API_VERSION,
    ErrorCode,
    FrameHeader,
    dumps,
    encode_frame,
    is_compatible_version,
    loads,
)
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed

from . import __version__
from .config import MockConfig
from .sim import MockArm, SyntheticCameras, parse_action

_LATE_ACTION = "late_action"
_MAX_SEQ = 2**64 - 1  # FrameHeader.obs_seq is u64


class SessionEnd(Exception):
    """An expected failure: send ``error`` with ``code`` and close the session."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class SessionStats:
    """Everything contract §7 measures, reset together with the tick sequence."""

    t0: float | None = None
    tick: int = 0
    late_actions: int = 0
    last_capture_ns: int | None = None
    captures: list[float] = field(default_factory=list)


class Session:
    """The protocol state machine for one connected client."""

    def __init__(self, config: MockConfig, manifest: Mapping[str, Any]) -> None:
        self._config = config
        self._manifest = manifest
        self._arm = MockArm()
        self._cameras = SyntheticCameras(config.image_width, config.image_height)
        self._camera_keys = tuple(manifest["cameras"])
        self._period_s = 1.0 / config.rate_hz
        self._stats = SessionStats()
        self._session_id = uuid.uuid4().hex

    async def run(self, websocket: ServerConnection) -> None:
        """Serve one session until ``close``, an error, or the peer disappears."""
        try:
            await self._handshake(websocket)
            await self._request_loop(websocket)
        except SessionEnd as end:
            await send_error(websocket, end.code, end.message)
        except ConnectionClosed:
            return

    async def _handshake(self, websocket: ServerConnection) -> None:
        message = await self._receive(websocket)
        if message.get("type") != "hello":
            raise SessionEnd(ErrorCode.PROTOCOL, "the first message must be 'hello'")
        version = message.get("api_version")
        if not isinstance(version, str) or not is_compatible_version(version):
            raise SessionEnd(ErrorCode.API_VERSION, f"unsupported api_version {version!r}")
        await websocket.send(dumps(_welcome(self._session_id, self._manifest)))

    async def _receive(self, websocket: ServerConnection) -> dict[str, Any]:
        try:
            raw = await asyncio.wait_for(websocket.recv(), self._config.action_timeout_s)
        except asyncio.TimeoutError as exc:
            raise SessionEnd(
                ErrorCode.ACTION_TIMEOUT,
                f"no request within {self._config.action_timeout_s} s",
            ) from exc
        if isinstance(raw, bytes):
            raise SessionEnd(ErrorCode.PROTOCOL, "client messages must be JSON text")
        try:
            return loads(raw)
        except ValueError as exc:
            raise SessionEnd(ErrorCode.PROTOCOL, str(exc)) from exc

    async def _request_loop(self, websocket: ServerConnection) -> None:
        while True:
            message = await self._receive(websocket)
            if not await self._dispatch(websocket, message):
                return

    async def _dispatch(self, websocket: ServerConnection, message: Mapping[str, Any]) -> bool:
        kind = message.get("type")
        if kind == "reset":
            await self._reset(websocket, _request_seq(message))
        elif kind == "step":
            await self._step(websocket, message, _request_seq(message))
        elif kind == "spec":
            await self._spec(websocket, _request_seq(message))
        elif kind == "close":
            await websocket.send(dumps({"type": "closed"}))
            return False
        else:
            raise SessionEnd(ErrorCode.PROTOCOL, f"unknown message type {kind!r}")
        return True

    async def _reset(self, websocket: ServerConnection, seq: int) -> None:
        self._stats = SessionStats(t0=time.monotonic())
        self._arm.reset()
        await self._send_observation(websocket, seq=seq, prev_action=None, warnings=[])

    async def _step(self, websocket: ServerConnection, message: Mapping[str, Any], seq: int) -> None:
        t0 = self._stats.t0
        if t0 is None:
            raise SessionEnd(ErrorCode.PROTOCOL, "'step' before 'reset'")
        if "action" not in message:
            raise SessionEnd(ErrorCode.PROTOCOL, "'step' is missing 'action'")
        action, problem = parse_action(message["action"])
        if problem is not None:
            raise SessionEnd(ErrorCode.INVALID_ACTION, problem)
        arrived = time.monotonic()
        apply_ns = time.monotonic_ns()
        self._apply(action)
        step_number = self._stats.tick + 1
        late_ms = (arrived - (t0 + step_number * self._period_s)) * 1000.0
        if late_ms > 0:
            self._stats.late_actions += 1
            await websocket.send(dumps(_late_status(late_ms)))
        else:
            await asyncio.sleep(-late_ms / 1000.0)
        self._stats.tick = step_number
        warnings = [_LATE_ACTION] if late_ms > 0 else []
        await self._send_observation(
            websocket,
            seq=seq,
            prev_action={"seq": seq, "t_apply_ns": apply_ns},
            warnings=warnings,
        )

    async def _spec(self, websocket: ServerConnection, seq: int) -> None:
        data = {
            "control_rate_hz": self._config.rate_hz,
            "achieved_rate_hz": self._achieved_rate_hz(),
            "n_ticks": self._stats.tick,
            "late_actions": self._stats.late_actions,
            "action_normalizations": self._arm.normalizations,
            "tick_jitter_ms": self._tick_jitter_ms(),
            "build": {"artoo": __version__, "protocol": API_VERSION},
        }
        await websocket.send(dumps({"type": "spec_response", "request_seq": seq, "data": data}))

    async def _send_observation(
        self,
        websocket: ServerConnection,
        seq: int,
        prev_action: Mapping[str, Any] | None,
        warnings: list[str],
    ) -> None:
        capture_ns = time.monotonic_ns()
        last_ns = self._stats.last_capture_ns
        dt_ns = 0 if last_ns is None else capture_ns - last_ns
        self._stats.last_capture_ns = capture_ns
        self._stats.captures.append(capture_ns / 1e9)
        images = self._cameras.render(self._stats.tick)
        entries = [_image_entry(key, capture_ns, images[key]) for key in self._camera_keys]
        data = {
            "tick": self._stats.tick,
            "t_capture_ns": capture_ns,
            "dt_ns": dt_ns,
            "prev_action": prev_action,
            "values": self._arm.observe(),
            "images": entries,
            "warnings": warnings,
        }
        await websocket.send(dumps({"type": "observation", "request_seq": seq, "data": data}))
        for key, entry in zip(self._camera_keys, entries):
            header = FrameHeader(
                key=key,
                obs_seq=seq,
                t_capture_ns=capture_ns,
                width=entry["width"],
                height=entry["height"],
            )
            await websocket.send(encode_frame(header, images[key].tobytes()))

    def _apply(self, action: tuple[float, ...] | None) -> None:
        if action is None:
            self._arm.step_toward_target()
        else:
            self._arm.apply(action)

    def _achieved_rate_hz(self) -> float:
        t0 = self._stats.t0
        if t0 is None or self._stats.tick == 0:
            return 0.0
        wall_s = time.monotonic() - t0
        return self._stats.tick / wall_s if wall_s > 0 else 0.0

    def _tick_jitter_ms(self) -> float:
        captures = self._stats.captures
        periods = [later - earlier for earlier, later in zip(captures, captures[1:])]
        if not periods:
            return 0.0
        return statistics.pstdev(periods) * 1000.0


async def send_error(websocket: ServerConnection, code: ErrorCode, message: str) -> None:
    """Send one terminal ``error`` message; a vanished peer is not an error."""
    try:
        await websocket.send(dumps(_error_message(code, message)))
    except ConnectionClosed:
        return


def _request_seq(message: Mapping[str, Any]) -> int:
    seq = message.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or not 0 <= seq <= _MAX_SEQ:
        raise SessionEnd(ErrorCode.PROTOCOL, "request is missing an integer 'seq' in 0..2**64-1")
    return seq


def _welcome(session_id: str, manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "type": "welcome",
        "api_version": API_VERSION,
        "session_id": session_id,
        "server": {"name": "artoo", "version": __version__},
        "manifest": dict(manifest),
    }


def _error_message(code: ErrorCode, message: str) -> dict[str, Any]:
    return {"type": "error", "code": code.value, "message": message, "recoverable": False}


def _late_status(late_ms: float) -> dict[str, Any]:
    return {
        "type": "status",
        "level": "warning",
        "code": _LATE_ACTION,
        "message": f"action arrived {late_ms:.0f} ms late",
    }


def _image_entry(key: str, capture_ns: int, image: np.ndarray) -> dict[str, Any]:
    height, width = image.shape[:2]
    return {
        "key": key,
        "t_capture_ns": capture_ns,
        "width": int(width),
        "height": int(height),
        "encoding": "rgb8",
        "bytes": int(image.size),
    }
