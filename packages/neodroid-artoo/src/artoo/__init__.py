"""artoo: the neodroid station server.

``artoo.mock`` is the M0 mock station (console script ``artoo-mock``);
``artoo.cli`` is the real station (console script ``artoo``), which selects fake
or hardware backends from ``artoo.toml``. Importing this package never imports a
hardware SDK.
"""

__version__ = "0.1.0"
