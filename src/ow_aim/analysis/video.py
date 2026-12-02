"""Sequential frame reading with exact timestamps (PyAV)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Sequence

import os

import av
import cv2
import numpy as np

from ow_aim.core.layout import Rect

_PLANAR_420 = ("yuv420p", "yuvj420p")


@dataclass
class Frame:
    index: int  # decode order index (0-based)
    t: float  # presentation time in seconds
    _gray: Optional[np.ndarray] = field(default=None, repr=False)
    bgr: Optional[np.ndarray] = None
    crops: list = field(default_factory=list)  # BGR crops for the requested color_rects
    av_frame: Optional[av.VideoFrame] = field(default=None, repr=False)  # valid only during this loop step

    @property
    def gray(self) -> np.ndarray:
        """Full recorded frame, luma (uint8). Copied out on first use: passes that only need a
        colour region of some frames don't pay for it."""
        if self._gray is None:
            if self.av_frame is None:
                raise ValueError("decoded frame no longer available")
            self._gray = _luma(self.av_frame)
        return self._gray

    def region_bgr(self, r: Rect) -> np.ndarray:
        """BGR of a region, converted on demand (only frames that need colour pay for it)."""
        if self.av_frame is None:
            raise ValueError("decoded frame no longer available")
        return _bgr_region(self.av_frame, r)


def _plane(frame: av.VideoFrame, i: int) -> np.ndarray:
    plane = frame.planes[i]
    buf = np.frombuffer(plane, dtype=np.uint8).reshape(plane.height, plane.line_size)
    return buf[:, : plane.width]


def _luma(frame: av.VideoFrame) -> np.ndarray:
    if frame.format.name in _PLANAR_420 + ("nv12", "yuv422p", "yuv444p"):
        return _plane(frame, 0).copy()
    return frame.to_ndarray(format="gray")


def _bgr_region(frame: av.VideoFrame, r: Rect) -> np.ndarray:
    """BGR of a small region straight from the YUV planes (no full-frame conversion)."""
    x0, y0 = r.x & ~1, r.y & ~1
    x1, y1 = (r.x + r.w + 1) & ~1, (r.y + r.h + 1) & ~1
    if frame.format.name == "nv12":  # what the GPU decoder hands back: Y plane + interleaved UV plane
        y = _plane(frame, 0)[y0:y1, x0:x1]
        pl = frame.planes[1]
        uv = np.frombuffer(pl, dtype=np.uint8).reshape(pl.height, pl.line_size)[y0 // 2 : y1 // 2, x0:x1]
        h, w = y.shape
        nv12 = np.concatenate([y.ravel(), uv.ravel()]).reshape(h * 3 // 2, w)
        bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
        return bgr[r.y - y0 : r.y - y0 + r.h, r.x - x0 : r.x - x0 + r.w]
    if frame.format.name not in _PLANAR_420:
        return frame.to_ndarray(format="bgr24")[r.y : r.y + r.h, r.x : r.x + r.w]
    y = _plane(frame, 0)[y0:y1, x0:x1]
    u = _plane(frame, 1)[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2]
    v = _plane(frame, 2)[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2]
    h, w = y.shape
    i420 = np.concatenate([y.ravel(), u.ravel(), v.ravel()]).reshape(h * 3 // 2, w)
    bgr = cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420)
    return bgr[r.y - y0 : r.y - y0 + r.h, r.x - x0 : r.x - x0 + r.w]


_gpu_ok: Optional[bool] = None  # per process: None = not tried yet


def gpu_decode_enabled() -> bool:
    """GPU (NVIDIA NVDEC) decoding unless OW_AIM_GPU_DECODE=0 or it failed before in this process.

    Measured on an RTX 3050 laptop: ~3,000 frames/s for 4+ parallel decoders (CPU: ~1,700 with
    12 processes) at 1/8 of the CPU time per frame, ~128 MB GPU memory per decoder.
    """
    if os.environ.get("OW_AIM_GPU_DECODE", "1") == "0":
        return False
    return _gpu_ok is not False


def _open(path: Path | str, gpu: bool):
    global _gpu_ok
    if gpu:
        try:
            from av.codec.hwaccel import HWAccel

            c = av.open(str(path), hwaccel=HWAccel(device_type="cuda", allow_software_fallback=True))
            _gpu_ok = True
            return c, True
        except Exception:
            _gpu_ok = False  # no NVIDIA GPU / driver: use the CPU from now on
    return av.open(str(path)), False


def iter_frames(
    path: Path | str,
    with_color: bool = False,
    keyframes_only: bool = False,
    start_s: float = 0.0,
    color_rects: Optional[Sequence[Rect]] = None,
    threads: Optional[int] = None,
    gpu: Optional[bool] = None,
) -> Iterator[Frame]:
    """threads=1 inside parallel workers: one CPU decode thread per process (many processes each
    spawning a decoder thread pool fight over the same cores). gpu=None: use the GPU if available."""
    container, on_gpu = _open(path, gpu_decode_enabled() if gpu is None else gpu)
    with container:
        stream = container.streams.video[0]
        if on_gpu:
            stream.thread_type = "AUTO"
        elif threads == 1:
            stream.thread_type = "NONE"
        else:
            stream.thread_type = "AUTO"
            if threads:
                stream.codec_context.thread_count = threads
        if keyframes_only:
            stream.codec_context.skip_frame = "NONKEY"
        if start_s > 0:
            container.seek(int(start_s / stream.time_base), stream=stream, backward=True)
        tb = float(stream.time_base)
        rate = float(stream.average_rate) if stream.average_rate else 60.0
        for i, frame in enumerate(container.decode(stream)):
            t = frame.pts * tb if frame.pts is not None else i / rate
            if t + 1e-6 < start_s:
                continue
            yield Frame(
                index=i,
                t=t,
                bgr=frame.to_ndarray(format="bgr24") if with_color else None,
                crops=[_bgr_region(frame, r) for r in color_rects] if color_rects else [],
                av_frame=frame,
            )


def crop(img: np.ndarray, r: Rect) -> np.ndarray:
    return img[r.y : r.y + r.h, r.x : r.x + r.w]


def downscale(img: np.ndarray, s: float) -> np.ndarray:
    if s == 1.0:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
