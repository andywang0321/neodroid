"""Recording message builders for the client tests (not a test module)."""

from __future__ import annotations

from typing import Any

from neodroid_protocol.codec import dumps

DATASET = "pick-block"
TASK = "pick up the block"
FORMAT = "v3.0"


def record_started_message(request_seq: int, **fields: Any) -> str:
    data = {"dataset": DATASET, "format": FORMAT, "task": TASK, "episode_index": 0}
    data.update(fields)
    return _message("record_started", request_seq, data)


def record_stopped_message(request_seq: int, **fields: Any) -> str:
    data = {
        "dataset": DATASET,
        "format": FORMAT,
        "episode_index": 0,
        "outcome": "success",
        "success": 1.0,
        "frames": 3,
    }
    data.update(fields)
    return _message("record_stopped", request_seq, data)


def record_discarded_message(request_seq: int, **fields: Any) -> str:
    data = {"dataset": DATASET, "format": FORMAT, "episode_index": 0}
    data.update(fields)
    return _message("record_discarded", request_seq, data)


def recording_error_message(request_seq: int, code: str = "dataset_error", message: str = "disk full") -> str:
    return dumps({"type": "recording_error", "request_seq": request_seq, "code": code, "message": message})


def _message(kind: str, request_seq: int, data: dict[str, Any]) -> str:
    return dumps({"type": kind, "request_seq": request_seq, "data": data})
