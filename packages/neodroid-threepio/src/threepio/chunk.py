"""Chunked policy helper: one action per step, optional background prefetch.

π0.5 emits a chunk of actions per inference. ``ChunkedPolicy`` caches the
chunk, pops one action per ``act`` call, and (optionally) refreshes the next
chunk on a background thread while the current one is being consumed.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from typing import Any, Protocol, Union, cast

import numpy as np

from .exceptions import ProtocolError, ThreepioError

ACTION_SIZE = 8
DEFAULT_HORIZON = 15
PREFETCH_THREAD_NAME = "threepio-prefetch"


class Inferable(Protocol):
    """An ``openpi_client``-style policy exposing ``infer(observation)``."""

    def infer(self, observation: Mapping[str, Any]) -> Any: ...


Policy = Union[Callable[[Mapping[str, Any]], Any], Inferable]


class ChunkedPolicy:
    """Wrap a chunked policy as a one-action-per-call policy."""

    def __init__(self, policy: Policy, horizon: int = DEFAULT_HORIZON, prefetch: bool = True) -> None:
        if not callable(policy) and not callable(getattr(policy, "infer", None)):
            raise ProtocolError("policy must be callable or expose infer()")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ProtocolError("horizon must be a positive integer")
        self._policy = policy
        self._horizon = horizon
        self._prefetch_enabled = prefetch
        self._chunk: np.ndarray | None = None
        self._index = 0
        self._pending: threading.Thread | None = None
        self._pending_chunk: np.ndarray | None = None
        self._pending_error: BaseException | None = None
        self._lock = threading.Lock()
        self._closed = False

    def act(self, obs: Mapping[str, Any]) -> np.ndarray:
        """Return the next action of shape ``(8,)``, inferring a chunk when empty."""
        if self._closed:
            raise ThreepioError("ChunkedPolicy is closed")
        if self._exhausted():
            self._install(self._collect(obs))
        chunk = self._chunk
        if chunk is None:
            raise ProtocolError("no action chunk is available")
        action = chunk[self._index].copy()
        self._index += 1
        self._maybe_prefetch(obs)
        return action

    def close(self) -> None:
        """Stop prefetching and wait for an in-flight refresh to finish."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = self._pending
        if pending is not None:
            pending.join()
        with self._lock:
            self._pending = None
            self._pending_chunk = None
            self._pending_error = None
            self._chunk = None
            self._index = 0

    def __enter__(self) -> ChunkedPolicy:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _exhausted(self) -> bool:
        return self._chunk is None or self._index >= len(self._chunk)

    def _install(self, chunk: np.ndarray) -> None:
        # ``horizon`` is how many actions of a chunk are executed open-loop
        # (DROID+ executes 10 of π0.5's 15, for example).
        self._chunk = chunk[: self._horizon]
        self._index = 0

    def _collect(self, obs: Mapping[str, Any]) -> np.ndarray:
        with self._lock:
            pending = self._pending
        if pending is None:
            return self._infer(obs)
        pending.join()
        with self._lock:
            chunk = self._pending_chunk
            error = self._pending_error
            self._pending = None
            self._pending_chunk = None
            self._pending_error = None
        if error is not None:
            raise error
        if chunk is None:
            raise ProtocolError("prefetch produced no chunk")
        return chunk

    def _infer(self, obs: Mapping[str, Any]) -> np.ndarray:
        infer = getattr(self._policy, "infer", None)
        result = infer(obs) if callable(infer) else cast(Callable[[Mapping[str, Any]], Any], self._policy)(obs)
        return _as_chunk(result)

    def _maybe_prefetch(self, obs: Mapping[str, Any]) -> None:
        if not self._prefetch_enabled:
            return
        with self._lock:
            if self._closed or self._pending is not None or self._chunk is None:
                return
            remaining = len(self._chunk) - self._index
            if remaining > self._horizon // 2:
                return
            thread = threading.Thread(target=self._prefetch, args=(obs,), name=PREFETCH_THREAD_NAME, daemon=True)
            self._pending = thread
        thread.start()

    def _prefetch(self, obs: Mapping[str, Any]) -> None:
        try:
            chunk = self._infer(obs)
        except BaseException as exc:  # re-raised by the next ``act``
            with self._lock:
                self._pending_error = exc
            return
        with self._lock:
            self._pending_chunk = chunk


def _as_chunk(result: Any) -> np.ndarray:
    raw = result
    if isinstance(result, Mapping):
        raw = result.get("actions")
        if raw is None:
            raise ProtocolError("policy result dict must carry the 'actions' chunk")
    try:
        chunk = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"policy chunk is not numeric: {exc}") from exc
    if chunk.ndim != 2 or chunk.shape[1] != ACTION_SIZE:
        raise ProtocolError(f"policy chunk must have shape (n, {ACTION_SIZE}), got {chunk.shape}")
    if chunk.shape[0] < 1:
        raise ProtocolError("policy returned an empty action chunk")
    if not bool(np.isfinite(chunk).all()):
        raise ProtocolError("policy returned a non-finite action")
    return chunk
