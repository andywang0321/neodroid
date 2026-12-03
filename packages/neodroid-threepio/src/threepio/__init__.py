"""threepio: the neodroid client.

The public surface is ``Robot`` with ``reset()`` / ``step()`` / ``spec()``,
the ``ChunkedPolicy`` helper, the π0.5-DROID adapters in ``threepio.droid``,
and the documented exception hierarchy.
"""

from ._version import __version__
from .chunk import ChunkedPolicy
from .exceptions import (
    ActionTimeout,
    Disconnected,
    ProtocolError,
    SessionBusy,
    StationError,
    ThreepioError,
)
from .manifest import parse_manifest
from .robot import Robot

__all__ = [
    "ActionTimeout",
    "ChunkedPolicy",
    "Disconnected",
    "ProtocolError",
    "Robot",
    "SessionBusy",
    "StationError",
    "ThreepioError",
    "parse_manifest",
    "__version__",
]
