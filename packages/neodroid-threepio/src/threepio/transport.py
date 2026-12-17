"""The socket boundary: a ``Transport`` port and its websocket-client adapter.

This is the only module in ``threepio`` allowed to touch a socket library
(contract §1).
"""

from __future__ import annotations

import contextlib
import threading
from typing import Any, Protocol, cast

import websocket

from .exceptions import ActionTimeout, Disconnected

DEFAULT_TIMEOUT_S = 5.0
PING_INTERVAL_S = 1.0
MAX_MISSED_PINGS = 3


class Transport(Protocol):
    """The text/binary port the client speaks through; replaceable in tests."""

    def send_text(self, text: str) -> None: ...

    def recv(self, timeout_s: float | None = None) -> str | bytes: ...

    def close(self) -> None: ...


class WebSocketTransport:
    """A synchronous ``websocket-client`` adapter; failures are ``Disconnected``."""

    def __init__(self, host: str, port: int, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self._socket = _connect(host, port, timeout_s)
        self._closed = False
        self._keepalive = _Keepalive(self._socket)
        self._keepalive.start()

    def send_text(self, text: str) -> None:
        if self._closed:
            raise Disconnected("the transport is closed")
        try:
            self._socket.send(text)
        except (OSError, websocket.WebSocketException) as exc:
            raise Disconnected(f"send failed: {exc}") from exc

    def recv(self, timeout_s: float | None = None) -> str | bytes:
        previous = None
        if timeout_s is not None:
            previous = self._socket.gettimeout()
            self._socket.settimeout(timeout_s)
        try:
            return cast("str | bytes", self._socket.recv())
        except websocket.WebSocketTimeoutException as exc:
            within = "the socket timeout" if timeout_s is None else f"{timeout_s:g} s"
            raise ActionTimeout(f"the station did not answer within {within}") from exc
        except (OSError, websocket.WebSocketException) as exc:
            raise Disconnected(f"receive failed: {exc}") from exc
        finally:
            if previous is not None:
                self._socket.settimeout(previous)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._keepalive.stop()
        with contextlib.suppress(OSError, websocket.WebSocketException):
            self._socket.close()


def _connect(host: str, port: int, timeout_s: float) -> Any:
    url = f"ws://{host}:{port}"
    try:
        return websocket.create_connection(url, timeout=timeout_s)
    except (OSError, websocket.WebSocketException) as exc:
        raise Disconnected(f"cannot connect to {url}: {exc}") from exc


class _Keepalive:
    """Pings the station once a second; three failed pings abort the socket."""

    def __init__(self, socket: Any) -> None:
        self._socket = socket
        self._stop = threading.Event()
        self._misses = 0
        self._thread = threading.Thread(target=self._run, name="threepio-keepalive", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.wait(PING_INTERVAL_S):
            if self._ping():
                self._misses = 0
                continue
            self._misses += 1
            if self._misses >= MAX_MISSED_PINGS:
                self._abort()
                return

    def _ping(self) -> bool:
        try:
            self._socket.ping()
        except (OSError, websocket.WebSocketException):
            return False
        return True

    def _abort(self) -> None:
        with contextlib.suppress(OSError, websocket.WebSocketException):
            self._socket.abort()
