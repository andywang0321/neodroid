"""Deterministic fake camera for development and tests (contract §2/§5).

The camera is pure: no clock, no randomness, and no sleeps.  The image depends
only on the number of frames read so far, so a client test can prove freshness
by reading twice and comparing the payloads.
"""

from __future__ import annotations

import numpy as np

from ..datasets_config import DEFAULT_RECORD_HEIGHT, DEFAULT_RECORD_WIDTH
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
    ``read_full`` renders the same pattern at the record resolution; both
    reads share one frame counter and timestamp.
    """

    def __init__(
        self,
        width: int = 320,
        height: int = 180,
        record_width: int = DEFAULT_RECORD_WIDTH,
        record_height: int = DEFAULT_RECORD_HEIGHT,
    ) -> None:
        self.width = width
        self.height = height
        self.record_width = record_width
        self.record_height = record_height
        self._reads = 0
        self._t_capture_ns = 0
        self._open = False
        self.paused = False
        self._last_frame: CameraFrame | None = None
        self._last_full_frame: CameraFrame | None = None

    def open(self) -> HardwareFault | None:
        """Mark the stream usable; always succeeds."""
        self._open = True
        return None

    def read(self) -> CameraFrame | HardwareFault:
        """Return one new RGB8 frame, or a ``camera`` fault before ``open``."""
        return self._capture(self.width, self.height, full=False)

    def read_full(self) -> CameraFrame | HardwareFault:
        """Return one new RGB8 frame at the record resolution."""
        return self._capture(self.record_width, self.record_height, full=True)

    def _capture(self, width: int, height: int, *, full: bool) -> CameraFrame | HardwareFault:
        if not self._open:
            return HardwareFault(kind="camera", message="fake camera is not open")
        last = self._last_full_frame if full else self._last_frame
        if self.paused:
            if last is None:
                return HardwareFault(kind="camera", message="fake camera is paused before its first frame")
            return last
        frame = CameraFrame(
            rgb=self._render(self._reads, width, height),
            t_capture_ns=self._t_capture_ns + FRAME_PERIOD_NS,
        )
        self._t_capture_ns = frame.t_capture_ns
        self._reads += 1
        if full:
            self._last_full_frame = frame
        else:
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
        self._last_full_frame = None

    def _render(self, index: int, width: int, height: int) -> np.ndarray:
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[:, :] = BACKGROUND
        left = (index * BAR_STEP_PX) % width
        image[:, left : left + BAR_WIDTH_PX] = BAR_COLOR
        image[:, : max(0, left + BAR_WIDTH_PX - width)] = BAR_COLOR
        image[index % height, :] = ROW_COLOR
        return image
