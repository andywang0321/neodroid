"""H.264/yuv420p encoding of recorded RGB frames, using PyAV only."""

from __future__ import annotations

import os
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from .frames import VIDEO_CODEC, VIDEO_CRF, VIDEO_GOP, VIDEO_PIX_FMT


def _encode_frames(container: av.container.OutputContainer, frames: Sequence[np.ndarray], fps: float) -> None:
    height, width = frames[0].shape[:2]
    stream = container.add_stream(
        VIDEO_CODEC,
        rate=Fraction(fps).limit_denominator(1000),
        width=width,
        height=height,
        pix_fmt=VIDEO_PIX_FMT,
        options={"g": str(VIDEO_GOP), "crf": str(VIDEO_CRF)},
    )
    for image in frames:
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)


def encode_video(path: Path, frames: Sequence[np.ndarray], fps: float) -> None:
    """Write RGB uint8 (H, W, 3) frames as an H.264/yuv420p MP4 at ``fps``; atomic on success."""
    if not frames:
        raise ValueError("cannot encode an empty video")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    try:
        with av.open(str(tmp), "w") as container:
            _encode_frames(container, frames, fps)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
