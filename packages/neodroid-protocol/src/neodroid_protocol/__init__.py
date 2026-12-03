"""neodroid wire protocol (stdlib only).

Exports the frozen types now; the codec and manifest helpers are added by the
protocol work package (``codec.py`` and ``manifest.py``, see
``docs/contract.md`` §10).
"""

from .types import (  # noqa: F401
    API_VERSION,
    DEFAULT_ACTION_TIMEOUT_S,
    DEFAULT_PORT,
    DEFAULT_RATE_HZ,
    ENCODING_RGB8,
    FRAME_HEADER_BYTES,
    FRAME_MAGIC,
    FRAME_VERSION,
    PROTOCOL_MAJOR,
    CameraSpec,
    ErrorCode,
    FrameHeader,
    Manifest,
    ValueSpec,
    is_compatible_version,
)

__version__ = "0.1.0"
