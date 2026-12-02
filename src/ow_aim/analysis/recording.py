"""A recorded video plus everything needed to interpret it (from .meta.json, or defaults)."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Optional

import av
import numpy as np

from ow_aim.core.config import Config
from ow_aim.core.layout import Layout, Rect, compute_layout
from ow_aim.core.meta import read_meta


class AnalysisError(Exception):
    pass


@dataclass
class Camera:
    """Pinhole model of the main region (pixels of the recorded main region)."""

    focal_px: float
    cx: float  # optical center, cv2 pixel-center convention
    cy: float

    def scaled(self, s: float) -> "Camera":
        # cv2.resize maps x -> (x + 0.5) * s - 0.5
        return Camera(self.focal_px * s, (self.cx + 0.5) * s - 0.5, (self.cy + 0.5) * s - 0.5)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.focal_px, 0, self.cx], [0, self.focal_px, self.cy], [0, 0, 1]], dtype=np.float64)


@dataclass
class Recording:
    video: Path
    layout: Layout
    fps: Fraction
    meta: Optional[dict]
    duration_s: Optional[float]
    frame_count: Optional[int]
    warnings: list[str] = field(default_factory=list)

    @property
    def analysis_dir(self) -> Path:
        return self.video.with_name(self.video.stem + ".analysis")

    @property
    def main_rect(self) -> Rect:
        return self.layout.main_frame

    @property
    def ammo_rect(self) -> Optional[Rect]:
        return self.layout.ammo_frame

    def camera(self) -> Camera:
        """Screen center inside the main region = optical axis."""
        W, H = self.layout.original_resolution
        src = self.layout.main_source
        cx = W / 2.0 - src.x - 0.5
        cy = H / 2.0 - src.y - 0.5
        return Camera(self.layout.focal_px, cx, cy)

    @property
    def obs_drop_ratio(self) -> Optional[float]:
        if not self.meta:
            return None
        return (self.meta.get("obs_stats") or {}).get("drop_ratio")


def _probe(video: Path) -> tuple[int, int, Optional[Fraction], Optional[float], Optional[int]]:
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        rate = Fraction(s.average_rate) if s.average_rate else None
        dur = float(s.duration * s.time_base) if s.duration else (c.duration / 1e6 if c.duration else None)
        return s.codec_context.width, s.codec_context.height, rate, dur, (s.frames or None)


def load_recording(video: Path | str, cfg: Optional[Config] = None) -> Recording:
    video = Path(video)
    if not video.exists():
        raise AnalysisError(f"영상 파일이 없어요: {video}")
    width, height, rate, dur, frames = _probe(video)
    meta = read_meta(video)
    warnings: list[str] = []
    if meta is not None:
        layout = Layout.from_dict(
            {
                "original_resolution": meta["original_resolution"],
                "fov_horizontal": meta["fov_horizontal"],
                "focal_px": meta["focal_px"],
                "frame_size": meta["layout"]["frame_size"],
                "regions": meta["layout"]["regions"],
            }
        )
        f = meta.get("fps") or {}
        fps = Fraction(int(f.get("numerator", 0)), int(f.get("denominator", 1))) if f.get("numerator") else (rate or Fraction(60))
        warnings.extend(meta.get("warnings") or [])
    else:
        # manual recording without meta -> fall back to settings (plan: config/default.yaml values)
        cfg = cfg or Config()
        applied = cfg.applied
        if applied and tuple(applied["layout"]["frame_size"]) == (width, height):
            layout = Layout.from_dict(applied["layout"])
        else:
            res = (1920, 1080)
            layout = compute_layout(res, cfg.ammo_for(res), float(cfg.get("layout.fov_horizontal", 103)))
        fps = rate or Fraction(60)
        warnings.append("no_meta")

    if (width, height) != tuple(layout.frame_size):
        raise AnalysisError(
            f"영상 해상도({width}×{height})가 녹화 정보({layout.frame_size[0]}×{layout.frame_size[1]})와 달라서 분석을 멈췄어요."
        )
    return Recording(video=video, layout=layout, fps=fps, meta=meta, duration_s=dur, frame_count=frames, warnings=warnings)
