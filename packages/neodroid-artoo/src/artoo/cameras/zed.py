"""ZED camera backend (contract §2/§5): a capture thread and RGB8 frames.

``pyzed`` is imported inside :meth:`ZedCamera.open` only, so importing this
module (and the station on a dev machine) works without the ZED SDK.  The SDK
delivers BGRA images; ``read`` converts them to RGB8 and resizes them to the
policy resolution with a pure numpy bilinear helper (no OpenCV, no Pillow).
"""

from __future__ import annotations

import contextlib
import threading
import time
from typing import Any

import numpy as np

from ..datasets_config import DEFAULT_RECORD_HEIGHT, DEFAULT_RECORD_WIDTH
from ..hardware.contract import CameraFrame, HardwareFault

CAMERA_FPS = 30
FIRST_FRAME_TIMEOUT_S = 2.0
JOIN_TIMEOUT_S = 2.0
PAUSE_POLL_S = 0.02
CAPTURE_THREAD_NAME = "zed-capture"


def _suppress_close(camera: Any) -> None:
    """Close a partially opened SDK camera; a failing close is not an error."""
    if camera is not None:
        with contextlib.suppress(Exception):
            camera.close()


def bilinear_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize an ``(h, w, 3)`` uint8 image to exactly ``(height, width, 3)``.

    Bilinear sampling at half-pixel centres, clipped to the source edges, so a
    same-size request is an exact (copied) identity and constant images stay
    constant at any size.
    """
    source_height, source_width = image.shape[:2]
    if (source_height, source_width) == (height, width):
        return image.copy()
    y0, y1, wy = _sample_axis(source_height, height)
    x0, x1, wx = _sample_axis(source_width, width)
    wx = wx[None, :, None]
    wy = wy[:, None, None]
    top = image[y0][:, x0] * (1.0 - wx) + image[y0][:, x1] * wx
    bottom = image[y1][:, x0] * (1.0 - wx) + image[y1][:, x1] * wx
    blended = top * (1.0 - wy) + bottom * wy
    return np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)


def _sample_axis(source: int, target: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return lower/upper source indices and the weight between them per target pixel."""
    scale = source / target
    positions = np.clip((np.arange(target) + 0.5) * scale - 0.5, 0.0, source - 1)
    lower = np.floor(positions).astype(np.intp)
    upper = np.minimum(lower + 1, source - 1)
    return lower, upper, positions - lower


class ZedCamera:
    """One ZED ``CameraPort``: HD720 BGRA grabs become resized RGB8 frames.

    ``open`` configures the camera for the policy stream, starts the grab thread,
    and waits for the first frame; ``read`` returns the freshest frame converted
    and resized to ``(height, width)``; ``close`` stops and joins the thread.
    """

    def __init__(
        self,
        serial: int,
        width: int,
        height: int,
        record_width: int = DEFAULT_RECORD_WIDTH,
        record_height: int = DEFAULT_RECORD_HEIGHT,
    ) -> None:
        self.serial = serial
        self.width = width
        self.height = height
        self.record_width = record_width
        self.record_height = record_height
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._first_frame = threading.Event()
        self._paused = threading.Event()
        self._camera: Any = None
        self._mat: Any = None
        self._success_code: Any = None
        self._left_view: Any = None
        self._frame_bgra: np.ndarray | None = None
        self._t_capture_ns = 0
        self._fault: HardwareFault | None = None
        self._thread: threading.Thread | None = None

    def open(self) -> HardwareFault | None:
        """Open the ZED at HD720/30 fps with depth off and start capture."""
        if self._camera is not None:
            return None
        try:
            import pyzed.sl as sl
        except ImportError:
            return HardwareFault(kind="camera", message="the ZED SDK (pyzed) is not installed")
        camera = None
        try:
            init = self._init_parameters(sl)
            camera = sl.Camera()
            status = camera.open(init)
        except Exception as exc:  # SDK failures are expected values, not crashes
            _suppress_close(camera)
            return HardwareFault(kind="camera", message=f"ZED open failed: {exc}")
        if status != sl.ERROR_CODE.SUCCESS:
            _suppress_close(camera)
            return HardwareFault(kind="camera", message=f"ZED open failed with status {status}")
        self._camera = camera
        self._mat = sl.Mat()
        self._success_code = sl.ERROR_CODE.SUCCESS
        self._left_view = sl.VIEW.LEFT
        self._reset_capture_state()
        self._start_capture()
        return self._await_first_frame()

    def pause(self) -> None:
        """Stop grabbing new frames while keeping the ZED SDK open."""
        self._paused.set()

    def resume(self) -> None:
        """Restart grabbing after :meth:`pause`."""
        self._paused.clear()

    def read(self) -> CameraFrame | HardwareFault:
        """Return the freshest frame as resized RGB8, or the capture fault."""
        snapshot = self._rgb_snapshot()
        if isinstance(snapshot, HardwareFault):
            return snapshot
        rgb, t_capture_ns = snapshot
        return CameraFrame(rgb=bilinear_resize(rgb, self.width, self.height), t_capture_ns=t_capture_ns)

    def read_full(self) -> CameraFrame | HardwareFault:
        """Return the native record-resolution RGB8 frame, or the capture fault."""
        snapshot = self._rgb_snapshot()
        if isinstance(snapshot, HardwareFault):
            return snapshot
        rgb, t_capture_ns = snapshot
        return CameraFrame(rgb=bilinear_resize(rgb, self.record_width, self.record_height), t_capture_ns=t_capture_ns)

    def _rgb_snapshot(self) -> tuple[np.ndarray, int] | HardwareFault:
        """The freshest BGRA frame converted to RGB8, before any resize."""
        with self._lock:
            opened = self._camera is not None
            fault = self._fault
            bgra = self._frame_bgra
            t_capture_ns = self._t_capture_ns
        if not opened:
            return HardwareFault(kind="camera", message="ZED camera is not open")
        if fault is not None:
            return fault
        if bgra is None:
            return HardwareFault(kind="camera", message="ZED camera has not produced a frame yet")
        return bgra[..., :3][..., ::-1].copy(), t_capture_ns

    def close(self) -> None:
        """Stop and join the capture thread, then close the camera; idempotent."""
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=JOIN_TIMEOUT_S)
        camera = self._camera
        self._camera = None
        self._mat = None
        if camera is not None:
            with contextlib.suppress(Exception):
                camera.close()

    def _init_parameters(self, sl: Any) -> Any:
        init = sl.InitParameters()
        init.camera_resolution = sl.RESOLUTION.HD720
        init.camera_fps = CAMERA_FPS
        init.depth_mode = sl.DEPTH_MODE.NONE
        init.set_from_serial_number(self.serial)
        return init

    def _start_capture(self) -> None:
        self._thread = threading.Thread(target=self._capture_loop, name=CAPTURE_THREAD_NAME, daemon=True)
        self._thread.start()

    def _capture_loop(self) -> None:
        camera = self._camera
        if camera is None:
            return
        while not self._stop.is_set():
            if self._paused.is_set():
                self._stop.wait(PAUSE_POLL_S)
                continue
            try:
                if camera.grab() != self._success_code:
                    self._record_fault("ZED grab failed")
                    return
                camera.retrieve_image(self._mat, self._left_view)
                bgra = np.array(self._mat.get_data(), dtype=np.uint8, copy=True)
            except Exception as exc:  # SDK failures are expected values, not crashes
                self._record_fault(f"ZED capture failed: {exc}")
                return
            with self._lock:
                self._frame_bgra = bgra
                self._t_capture_ns = time.monotonic_ns()
            self._first_frame.set()

    def _record_fault(self, message: str) -> None:
        with self._lock:
            if self._fault is None:
                self._fault = HardwareFault(kind="camera", message=message)
        self._first_frame.set()

    def _await_first_frame(self) -> HardwareFault | None:
        if not self._first_frame.wait(FIRST_FRAME_TIMEOUT_S):
            self.close()
            return HardwareFault(kind="camera", message="ZED produced no frame before the timeout")
        with self._lock:
            fault = self._fault
        if fault is not None:
            self.close()
            return fault
        return None

    def _reset_capture_state(self) -> None:
        self._stop.clear()
        self._first_frame.clear()
        self._paused.clear()
        with self._lock:
            self._frame_bgra = None
            self._t_capture_ns = 0
            self._fault = None
