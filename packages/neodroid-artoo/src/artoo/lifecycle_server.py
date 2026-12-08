"""The WebSocket server around a :class:`artoo.lifecycle.LifecycleManager`.

The server accepts one client at a time. The handshake is answered before the
hardware is ready; the first ``reset`` waits for the lifecycle to acquire the
station (or returns a retryable ``hardware_fault``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from neodroid_protocol import ErrorCode
from websockets.asyncio.server import ServerConnection

from .lifecycle import LifecycleManager
from .session import Session, SessionTiming, send_error


class LifecycleServer:
    """Serve one lifecycle-managed station session at a time."""

    def __init__(
        self,
        manager: LifecycleManager,
        manifest: Mapping[str, Any],
        timing: SessionTiming,
    ) -> None:
        self._manager = manager
        self._manifest = manifest
        self._timing = timing

    async def handler(self, websocket: ServerConnection) -> None:
        """Run one connection; a second client receives ``session_busy``."""
        if not self._manager.try_reserve():
            await send_error(websocket, ErrorCode.SESSION_BUSY, "another client owns the station")
            return
        try:
            session = Session(None, self._manifest, self._timing, gate=self._manager)
            await session.run(websocket)
        finally:
            self._manager.cancel_reservation()
