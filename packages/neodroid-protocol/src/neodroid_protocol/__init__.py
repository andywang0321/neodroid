"""neodroid wire protocol (stdlib only).

Frozen types (``types``), the JSON and binary codec (``codec``) and the
manifest helpers (``manifest``) form the shared wire contract; see
``docs/contract.md`` §10.
"""

from .codec import decode_frame, dumps, encode_frame, loads  # noqa: F401
from .manifest import manifest_from_dict, manifest_to_dict, validate_manifest  # noqa: F401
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
