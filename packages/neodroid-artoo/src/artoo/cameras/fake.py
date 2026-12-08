"""Deterministic fake camera for development and tests (contract §2/§5).

The camera is pure: no clock, no randomness, and no sleeps.  The image depends
only on the number of frames read so far, so a client test can prove freshness
by reading twice and comparing the payloads.
"""

from __future__ import annotations

import numpy as np

from ..hardware.contract import CameraFrame, HardwareFault

#: Pseudo capture period: 30 fps expressed in integer nanoseconds (33.33 ms).
FRAME_PERIOD_NS = 33_333_333

BACKGROUND = (18, 22, 30)
BAR_COLOR = (230, 70, 60)
ROW_COLOR = (200, 200, 200)
BAR_WIDTH_PX = 16
BAR_STEP_PX = 11


class FakeCamera:
    """A ``CameraPort`` whose frames are a deterministic moving bar.

    Every successful ``read`` advances the bar and the timestamp, so consecutive
    reads never return the same payload.  Two cameras constructed identically
    return identical sequences (the image budget of contract §2).
    """

    def __init__(self, width: int = 320, height: int = 180) -> None:
        self.width = width
        self.height = height
        self._reads = 0
        self._t_capture_ns = 0
        self._open = False
        self.paused = False
        self._last_frame: CameraFrame | None = None

    def open(self) -> HardwareFault | None:
        """Mark the stream usable; always succeeds."""
        self._open = True
        return None

    def read(self) -> CameraFrame | HardwareFault:
        """Return one new RGB8 frame, or a ``camera`` fault before ``open``."""
        if not self._open:
            return HardwareFault(kind="camera", message="fake camera is not open")
        if self.paused:
            if self._last_frame is None:
                return HardwareFault(kind="camera", message="fake camera is paused before its first frame")
            return self._last_frame
        frame = CameraFrame(rgb=self._render(self._reads), t_capture_ns=self._t_capture_ns + FRAME_PERIOD_NS)
        self._t_capture_ns = frame.t_capture_ns
        self._reads += 1
        self._last_frame = frame
        return frame

    def pause(self) -> None:
        """Stop serving new frames; the stream stays open."""
        self.paused = True

    def resume(self) -> None:
        """Allow new frames again."""
        self.paused = False

    def close(self) -> None:
        """Stop serving frames; idempotent."""
        self._open = False
        self.paused = False
        self._last_frame = None

    def _render(self, index: int) -> np.ndarray:
        image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        image[:, :] = BACKGROUND
        left = (index * BAR_STEP_PX) % self.width
        image[:, left : left + BAR_WIDTH_PX] = BAR_COLOR
        image[:, : max(0, left + BAR_WIDTH_PX - self.width)] = BAR_COLOR
        image[index % self.height, :] = ROW_COLOR
        return image
