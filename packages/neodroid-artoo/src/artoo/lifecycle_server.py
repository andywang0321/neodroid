"""The WebSocket server around a :class:`artoo.lifecycle.LifecycleManager`.

The server accepts one client at a time. The handshake is answered before the
hardware is ready; the first ``reset`` waits for the lifecycle to acquire the
station (or returns a retryable ``hardware_fault``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from neodroid_protocol import ErrorCode
from websockets.asyncio.server import ServerConnection

from .lifecycle import LifecycleManager
from .session import Session, SessionTiming, send_error

if TYPE_CHECKING:
    from .recording.recorder import Recorder


class LifecycleServer:
    """Serve one lifecycle-managed station session at a time."""

    def __init__(
        self,
        manager: LifecycleManager,
        manifest: Mapping[str, Any],
        timing: SessionTiming,
        recorder_factory: Callable[[], Recorder] | None = None,
    ) -> None:
        self._manager = manager
        self._manifest = manifest
        self._timing = timing
        self._recorder_factory = recorder_factory

    async def handler(self, websocket: ServerConnection) -> None:
        """Run one connection; a second client receives ``session_busy``."""
        if not self._manager.try_reserve():
            await send_error(websocket, ErrorCode.SESSION_BUSY, "another client owns the station")
            return
        try:
            recorder = self._recorder_factory() if self._recorder_factory is not None else None
            session = Session(None, self._manifest, self._timing, gate=self._manager, recorder=recorder)
            await session.run(websocket)
        finally:
            self._manager.cancel_reservation()
