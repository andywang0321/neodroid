"""Camera backends for the real station.

The station talks to cameras only through the frozen ``artoo.hardware.contract``
``CameraPort``.  Concrete backends live in sibling modules (``fake`` and
``zed``); the ZED SDK is imported only inside ``ZedCamera.open``.
"""

__all__: list[str] = []
