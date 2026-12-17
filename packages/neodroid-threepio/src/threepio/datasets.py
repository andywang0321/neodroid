"""The station's dataset HTTP service: list, download and delete (design D6).

HTTP error replies become ``DatasetError`` (with ``.status``); an unreachable
service becomes ``Disconnected``; malformed replies and invalid arguments
become ``ProtocolError``. A manifest ``recording.datasets_port`` of 0 means the
station has no dataset service: every helper raises ``DatasetError``.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import urllib.error
import urllib.request
from collections.abc import Mapping
from http.client import HTTPException
from pathlib import Path
from typing import Any

from .exceptions import DatasetError, Disconnected, ProtocolError

CHUNK_BYTES = 1 << 16
HTTP_TIMEOUT_S = 30.0
_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class DatasetService:
    """The dataset service on ``http://<host>:<port>``, where port is ``recording.datasets_port``."""

    def __init__(self, host: str, port: int, timeout_s: float = HTTP_TIMEOUT_S) -> None:
        self._host = host
        self._port = port
        self._timeout_s = timeout_s

    @property
    def base_url(self) -> str:
        """The service root; raises ``DatasetError`` when the station has no dataset service."""
        if self._port == 0:
            raise DatasetError("the station has no dataset service (recording.datasets_port is 0)")
        return f"http://{self._host}:{self._port}"

    def datasets(self) -> list[dict[str, Any]]:
        """Return the dataset entries the service reports (in its order)."""
        payload = self._json("GET", "/datasets")
        entries = payload.get("datasets")
        if not isinstance(entries, list) or not all(isinstance(entry, Mapping) for entry in entries):
            raise ProtocolError("dataset service /datasets must answer {'datasets': [...]}")
        return [dict(entry) for entry in entries]

    def delete(self, name: str) -> dict[str, Any]:
        """Delete one dataset and return the service's ``{'deleted': name}`` reply."""
        _check_name(name)
        payload = self._json("DELETE", f"/datasets/{name}")
        if payload.get("deleted") != name:
            raise ProtocolError(f"dataset service did not confirm deleting {name!r}")
        return dict(payload)

    def download(self, name: str, dest: str | Path) -> Path:
        """Download ``name`` as a tar.gz archive to ``dest`` and return its path.

        ``dest`` may be an existing directory (the archive is written as
        ``<name>.tar.gz`` inside it) or an archive file path. The archive is not
        extracted; that is left to the caller.
        """
        _check_name(name)
        path = _archive_path(name, dest)
        request = urllib.request.Request(self._url(f"/datasets/{name}/download"))
        with _open(request, self._timeout_s) as response:
            _write_archive(response, path)
        return path

    def _url(self, path: str) -> str:
        return self.base_url + path

    def _json(self, method: str, path: str) -> Mapping[str, Any]:
        request = urllib.request.Request(self._url(path), method=method)
        try:
            with _open(request, self._timeout_s) as response:
                raw = response.read()
        except (OSError, HTTPException) as exc:
            raise Disconnected(f"dataset service {method} {path} failed: {exc}") from exc
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ProtocolError(f"dataset service {method} {path} returned invalid JSON: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise ProtocolError(f"dataset service {method} {path} must answer a JSON object")
        return payload


def _open(request: urllib.request.Request, timeout_s: float) -> Any:
    try:
        return urllib.request.urlopen(request, timeout=timeout_s)
    except urllib.error.HTTPError as exc:
        raise _http_error(exc) from exc
    except (urllib.error.URLError, OSError, HTTPException) as exc:
        raise Disconnected(f"cannot reach the dataset service at {request.full_url}: {exc}") from exc


def _http_error(exc: urllib.error.HTTPError) -> DatasetError:
    try:
        body = exc.read()
    except (OSError, HTTPException):
        body = b""
    message = _error_message(body) or f"HTTP {exc.code} {exc.reason}"
    return DatasetError(message, status=exc.code)


def _error_message(body: bytes) -> str | None:
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if isinstance(payload, Mapping) and isinstance(payload.get("error"), str) and payload["error"]:
        return payload["error"]
    return None


def _write_archive(response: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = _content_length(response)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.name}.", delete=False) as out:
            temp_path = Path(out.name)
            received = _copy_response(response, out)
        if expected is not None and received != expected:
            raise Disconnected(f"the dataset download ended after {received} of {expected} bytes")
        os.replace(temp_path, path)
    except BaseException:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def _content_length(response: Any) -> int | None:
    raw = response.headers.get("Content-Length")
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _copy_response(response: Any, out: Any) -> int:
    received = 0
    while True:
        try:
            chunk = response.read(CHUNK_BYTES)
        except (OSError, HTTPException) as exc:
            raise Disconnected(f"the dataset download was interrupted: {exc}") from exc
        if not chunk:
            return received
        out.write(chunk)
        received += len(chunk)


def _archive_path(name: str, dest: str | Path) -> Path:
    target = Path(dest)
    if target.is_dir():
        return target / f"{name}.tar.gz"
    return target


def _check_name(name: str) -> None:
    if not isinstance(name, str) or _NAME_PATTERN.fullmatch(name) is None:
        raise ProtocolError(f"invalid dataset name {name!r}; names match [A-Za-z0-9][A-Za-z0-9._-]*")
