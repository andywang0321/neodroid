"""One WebSocket session: handshake, requests, observations (contract §3–§9).

The session owns the protocol state machine. In clock cadence it also owns the
clock: it applies an early action at the next grid boundary and reports
``late_action``. In client cadence the station applies on arrival and answers
immediately; the client owns the period. What moves and what is seen sits behind
a :class:`StationPort`, so the M0 mock and the M1 hardware station share this one
implementation. Expected failures leave through :class:`SessionEnd` and become a
wire ``error``, never a stack trace.
"""

from __future__ import annotations

import asyncio
import statistics
import time
import uuid
from collections.abc import Mapping
from typing import Any, NoReturn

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
from .hardware.contract import HardwareFault
from .session_support import (
    SessionEnd,
    SessionGate,
    SessionStats,
    SessionTiming,
    StationPort,
    send_error,
)

_LATE_ACTION = "late_action"
_MAX_SEQ = 2**64 - 1  # FrameHeader.obs_seq is u64


class Session:
    """The protocol state machine for one connected client."""

    def __init__(
        self,
        station: StationPort | None,
        manifest: Mapping[str, Any],
        timing: SessionTiming,
        gate: SessionGate | None = None,
    ) -> None:
        self._station = station
        self._manifest = manifest
        self._timing = timing
        self._gate = gate
        self._faulted = False
        self._camera_keys = tuple(manifest["cameras"])
        self._period_s = 1.0 / timing.rate_hz
        self._stats = SessionStats()
        self._session_id = uuid.uuid4().hex

    async def run(self, websocket: ServerConnection) -> None:
        """Serve one session until ``close``, an error, or the peer disappears."""
        try:
            await self._handshake(websocket)
            await self._request_loop(websocket)
        except SessionEnd as end:
            await send_error(websocket, end.code, end.message, end.recoverable)
        except ConnectionClosed:
            return
        finally:
            if self._gate is not None:
                await self._gate.release(self._faulted)

    async def _handshake(self, websocket: ServerConnection) -> None:
        message = await self._receive(websocket)
        if message.get("type") != "hello":
            raise SessionEnd(ErrorCode.PROTOCOL, "the first message must be 'hello'")
        version = message.get("api_version")
        if not isinstance(version, str) or not is_compatible_version(version):
            raise SessionEnd(ErrorCode.API_VERSION, f"unsupported api_version {version!r}")
        welcome = {
            "type": "welcome",
            "api_version": API_VERSION,
            "session_id": self._session_id,
            "server": {"name": "artoo", "version": __version__},
            "manifest": dict(self._manifest),
        }
        await websocket.send(dumps(welcome))

    async def _receive(self, websocket: ServerConnection) -> dict[str, Any]:
        try:
            raw = await asyncio.wait_for(websocket.recv(), self._timing.action_timeout_s)
        except asyncio.TimeoutError as exc:
            raise SessionEnd(ErrorCode.ACTION_TIMEOUT, f"no request within {self._timing.action_timeout_s} s") from exc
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
        station = await self._ensure_station()
        fault = await asyncio.to_thread(station.reset)
        if fault is not None:
            self._raise_fault(fault)
        self._stats = SessionStats(t0=time.monotonic())
        await self._send_observation(websocket, seq=seq, prev_action=None, warnings=[])

    async def _step(self, websocket: ServerConnection, message: Mapping[str, Any], seq: int) -> None:
        t0 = self._stats.t0
        if t0 is None:
            raise SessionEnd(ErrorCode.PROTOCOL, "'step' before 'reset'")
        if "action" not in message:
            raise SessionEnd(ErrorCode.PROTOCOL, "'step' is missing 'action'")
        arrived = time.monotonic()
        apply_ns = time.monotonic_ns()
        station = self._station
        if station is None:
            raise SessionEnd(ErrorCode.PROTOCOL, "'step' before 'reset'")
        outcome = station.apply(message["action"])
        if isinstance(outcome, HardwareFault):
            self._raise_fault(outcome)
        if outcome is not None:
            raise SessionEnd(ErrorCode.INVALID_ACTION, outcome)
        step_number = self._stats.tick + 1
        warnings = await self._wait_for_deadline(websocket, t0, arrived, step_number)
        self._stats.tick = step_number
        await self._send_observation(
            websocket,
            seq=seq,
            prev_action={"seq": seq, "t_apply_ns": apply_ns},
            warnings=warnings,
        )

    async def _wait_for_deadline(
        self, websocket: ServerConnection, t0: float, arrived: float, step_number: int
    ) -> list[str]:
        """Pace one tick; client cadence never waits and never warns."""
        if self._timing.client_paced:
            return []
        late_ms = (arrived - (t0 + step_number * self._period_s)) * 1000.0
        if late_ms > 0:
            self._stats.late_actions += 1
            message = f"action arrived {late_ms:.0f} ms late"
            status = {"type": "status", "level": "warning", "code": _LATE_ACTION, "message": message}
            await websocket.send(dumps(status))
            return [_LATE_ACTION]
        await asyncio.sleep(-late_ms / 1000.0)
        return []

    async def _spec(self, websocket: ServerConnection, seq: int) -> None:
        lifecycle = dict(self._gate.info()) if self._gate is not None else {}
        station_spec = self._station.spec() if self._station is not None else self._gate_spec()
        data = {
            "control_rate_hz": self._timing.rate_hz,
            "cadence": self._timing.cadence,
            "achieved_rate_hz": self._achieved_rate_hz(),
            "n_ticks": self._stats.tick,
            "late_actions": self._stats.late_actions,
            **dict(station_spec),
            "tick_jitter_ms": self._tick_jitter_ms(),
            "lifecycle": lifecycle,
            "build": {"artoo": __version__, "protocol": API_VERSION},
        }
        await websocket.send(dumps({"type": "spec_response", "request_seq": seq, "data": data}))

    async def _send_observation(
        self, websocket: ServerConnection, seq: int, prev_action: Mapping[str, Any] | None, warnings: list[str]
    ) -> None:
        capture_ns = time.monotonic_ns()
        last_ns = self._stats.last_capture_ns
        dt_ns = 0 if last_ns is None else capture_ns - last_ns
        self._stats.last_capture_ns = capture_ns
        self._stats.captures.append(capture_ns / 1e9)
        station = self._station
        if station is None:
            raise SessionEnd(ErrorCode.PROTOCOL, "an observation was requested before the station was acquired")
        values = station.observe()
        if isinstance(values, HardwareFault):
            self._raise_fault(values)
        images = station.images()
        if isinstance(images, HardwareFault):
            self._raise_fault(images)
        sizes = {key: image.shape[:2] for key, image in images.items()}
        entries = [
            {
                "key": key,
                "t_capture_ns": capture_ns,
                "width": int(sizes[key][1]),
                "height": int(sizes[key][0]),
                "encoding": "rgb8",
                "bytes": int(images[key].size),
            }
            for key in self._camera_keys
        ]
        data = {
            "tick": self._stats.tick,
            "t_capture_ns": capture_ns,
            "dt_ns": dt_ns,
            "prev_action": prev_action,
            "values": dict(values),
            "images": entries,
            "warnings": warnings,
        }
        await websocket.send(dumps({"type": "observation", "request_seq": seq, "data": data}))
        for key, entry in zip(self._camera_keys, entries):
            header = FrameHeader(
                key=key,
                obs_seq=seq,
                t_capture_ns=capture_ns,
                width=int(entry["width"]),
                height=int(entry["height"]),
            )
            await websocket.send(encode_frame(header, images[key].tobytes()))

    async def _ensure_station(self) -> StationPort:
        if self._station is not None:
            return self._station
        if self._gate is None:
            raise SessionEnd(ErrorCode.PROTOCOL, "this session has no station")
        acquired = await self._gate.acquire()
        if isinstance(acquired, HardwareFault):
            self._faulted = True
            raise SessionEnd(
                ErrorCode.HARDWARE_FAULT,
                f"{acquired.kind}: {acquired.message}",
                recoverable=True,
            )
        self._station = acquired
        return acquired

    def _raise_fault(self, fault: HardwareFault) -> NoReturn:
        self._faulted = True
        raise SessionEnd(ErrorCode.HARDWARE_FAULT, f"{fault.kind}: {fault.message}", recoverable=True)

    def _gate_spec(self) -> Mapping[str, Any]:
        return self._gate.station_spec() if self._gate is not None else {}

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


def __getattr__(name: str) -> Any:
    """Keep ``SingleSessionServer`` importable from this module without a cycle."""
    if name == "SingleSessionServer":
        from .single_server import SingleSessionServer

        return SingleSessionServer
    raise AttributeError(name)


def _request_seq(message: Mapping[str, Any]) -> int:
    seq = message.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or not 0 <= seq <= _MAX_SEQ:
        raise SessionEnd(ErrorCode.PROTOCOL, "request is missing an integer 'seq' in 0..2**64-1")
    return seq
