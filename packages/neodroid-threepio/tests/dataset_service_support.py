"""A tiny in-memory dataset HTTP service for the client tests (not a test module)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

ARCHIVE = b"\x1f\x8b" + b"fake-tar-gz-archive" * 5000
ENTRY = {
    "name": "pick-block",
    "format": "v3.0",
    "episodes": 2,
    "frames": 30,
    "tasks": ["pick up the block"],
    "size_bytes": 1234,
}


class FakeDatasetServer:
    """Serves the contract's dataset routes from in-memory state on a local port."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = [dict(ENTRY)]
        self.archives: dict[str, bytes] = {"pick-block": ARCHIVE}
        self.requests: list[tuple[str, str]] = []
        self.overrides: dict[tuple[str, str], tuple[int, str, bytes]] = {}
        self.short_read = False
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> int:
        handler = type("Handler", (_Handler,), {"service": self})
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return int(self._server.server_address[1])

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._server = None


class _Handler(BaseHTTPRequestHandler):
    service: FakeDatasetServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def _dispatch(self, method: str) -> None:
        path = urlsplit(self.path).path
        service = self.service
        service.requests.append((method, path))
        override = service.overrides.get((method, path))
        if override is not None:
            self._send(*override)
        elif method == "GET" and path == "/datasets":
            self._send_json(200, {"datasets": service.entries})
        elif method == "GET" and path.startswith("/datasets/") and path.endswith("/download"):
            self._download(path[len("/datasets/") : -len("/download")])
        elif method == "DELETE" and path.startswith("/datasets/"):
            self._delete(path[len("/datasets/") :])
        else:
            self._send_json(404, {"error": "not found"})

    def _download(self, name: str) -> None:
        archive = self.service.archives.get(name)
        if archive is None:
            self._send_json(404, {"error": f"dataset {name!r} not found"})
            return
        if self.service.short_read:
            self.send_response(200)
            self.send_header("Content-Type", "application/gzip")
            self.send_header("Content-Length", str(len(archive) + 100))
            self.end_headers()
            self.wfile.write(archive)
            return
        self._send(200, "application/gzip", archive)

    def _delete(self, name: str) -> None:
        if self.service.archives.pop(name, None) is None:
            self._send_json(404, {"error": f"dataset {name!r} not found"})
        else:
            self._send_json(200, {"deleted": name})

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        self._send(status, "application/json", json.dumps(payload).encode("utf-8"))

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
