"""The one-client-at-a-time server for a fixed session (M0/M1 compatibility)."""

from __future__ import annotations

from collections.abc import Callable

from neodroid_protocol import ErrorCode
from websockets.asyncio.server import ServerConnection

from .session import Session
from .session_support import send_error


class SingleSessionServer:
    """One client at a time (contract §9); a second connection gets ``session_busy``."""

    def __init__(self, session_factory: Callable[[], Session]) -> None:
        self._session_factory = session_factory
        self._busy = False

    async def handler(self, websocket: ServerConnection) -> None:
        """Serve one connection; expected failures never escape."""
        if self._busy:
            await send_error(websocket, ErrorCode.SESSION_BUSY, "another client owns the station")
            return
        self._busy = True
        try:
            await self._session_factory().run(websocket)
        finally:
            self._busy = False
