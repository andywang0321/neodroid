"""threepio: the neodroid client.

The public surface is ``Robot`` with reset/step/spec, recording and dataset
helpers, the ``ChunkedPolicy`` helper, the π0.5-DROID adapters in
``threepio.droid``, and the documented exception hierarchy.
"""

from ._version import __version__
from .chunk import ChunkedPolicy
from .droid import CARTESIAN_VELOCITY_MODE, DEFAULT_ACTION_MODE, JOINT_VELOCITY_MODE
from .exceptions import (
    ActionTimeout,
    DatasetError,
    Disconnected,
    ProtocolError,
    RecordingError,
    SessionBusy,
    StationError,
    ThreepioError,
)
from .manifest import parse_manifest
from .recording import RecordingHandle
from .robot import Robot

__all__ = [
    "ActionTimeout",
    "CARTESIAN_VELOCITY_MODE",
    "ChunkedPolicy",
    "DEFAULT_ACTION_MODE",
    "DatasetError",
    "Disconnected",
    "JOINT_VELOCITY_MODE",
    "ProtocolError",
    "RecordingError",
    "RecordingHandle",
    "Robot",
    "SessionBusy",
    "StationError",
    "ThreepioError",
    "parse_manifest",
    "__version__",
]
