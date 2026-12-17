"""The dataset HTTP service: list, archive download and delete (design 04 §Dataset HTTP service).

A standard-library ``ThreadingHTTPServer`` on its own daemon thread, bound to
``[datasets] host:port``. Every dataset name is validated against the safe
name rule before it is resolved; nothing outside the configured root can be
listed, archived or removed. ``start`` raises ``OSError`` when the address is
unavailable and ``stop`` joins the server thread.
"""

from __future__ import annotations

import json
import tarfile
import threading
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from .store import dataset_dir, delete_dataset, is_valid_name, list_datasets, root_path


class DatasetRequestHandler(BaseHTTPRequestHandler):
    """``GET /datasets``, ``GET /datasets/<name>/download`` and ``DELETE /datasets/<name>``."""

    protocol_version = "HTTP/1.0"
    server_version = "artoo-datasets/0.1"
    dataset_root: Path = Path(".")

    def do_GET(self) -> None:
        """List datasets or stream one dataset as ``<name>.tar.gz``."""
        parts = _segments(self.path)
        if parts == ["datasets"]:
            self._send_json(HTTPStatus.OK, {"datasets": list_datasets(self.dataset_root)})
        elif len(parts) == 3 and parts[0] == "datasets" and parts[2] == "download":
            self._download(parts[1])
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_DELETE(self) -> None:
        """Delete one dataset directory."""
        parts = _segments(self.path)
        if len(parts) != 2 or parts[0] != "datasets":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        name = parts[1]
        if not is_valid_name(name):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid dataset name {name!r}"})
            return
        if not delete_dataset(self.dataset_root, name):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"dataset {name!r} not found"})
            return
        self._send_json(HTTPStatus.OK, {"deleted": name})

    def log_message(self, format: str, *args: Any) -> None:
        """Keep per-request access logs off stderr; the CLI logs service lifecycle events."""

    def _download(self, name: str) -> None:
        if not is_valid_name(name):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid dataset name {name!r}"})
            return
        directory = dataset_dir(self.dataset_root, name)
        if directory is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"dataset {name!r} not found"})
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/gzip")
        self.send_header("Content-Disposition", f'attachment; filename="{name}.tar.gz"')
        self.end_headers()
        try:
            with tarfile.open(fileobj=self.wfile, mode="w|gz") as archive:
                archive.add(directory, arcname=name)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _send_json(self, status: HTTPStatus, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _DatasetHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class DatasetService:
    """The dataset HTTP service on a background thread; ``start``/``stop`` own the socket."""

    def __init__(self, root: str | Path, host: str = "0.0.0.0", port: int = 9091) -> None:
        self._root = root_path(root)
        self._host = host
        self._port = port
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        """The bound port, or the configured port before ``start``."""
        if self._server is None:
            return self._port
        return int(self._server.server_address[1])

    def start(self) -> None:
        """Bind and serve on a daemon thread; an unavailable address raises ``OSError``."""
        if self._server is not None:
            return
        handler = _handler_for(self._root)
        server = _DatasetHTTPServer((self._host, self._port), handler)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, name="artoo-datasets", daemon=True
        )
        self._server, self._thread = server, thread
        thread.start()

    def stop(self) -> None:
        """Stop serving and join the thread; a service that never started is a no-op."""
        server, thread = self._server, self._thread
        self._server, self._thread = None, None
        if server is None:
            return
        server.shutdown()
        server.server_close()
        if thread is not None:
            thread.join(timeout=5.0)


def _segments(path: str) -> list[str]:
    """The URL-decoded path segments of a request target."""
    raw = urlsplit(path).path
    return [unquote(part) for part in raw.split("/") if part]


def _handler_for(root: Path) -> type[DatasetRequestHandler]:
    class BoundHandler(DatasetRequestHandler):
        dataset_root = root

    return BoundHandler
