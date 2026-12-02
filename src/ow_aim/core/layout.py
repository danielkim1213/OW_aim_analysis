"""Recording layout math (pure functions, no I/O).

The recorded video is a composite of two regions of the game screen, copied 1:1:
  - main: a centered region that always covers the same view angle, whatever the resolution
  - ammo: the ammo counter, whose position must be measured per resolution

The FHD reference (1000x640 centered on 1920x1080) only defines *which view angle* to record.
At other resolutions the main region is recomputed so it covers the same angle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

DEFAULT_FOV = 103.0
REFERENCE_RESOLUTION = (1920, 1080)
REFERENCE_MAIN_SIZE = (1000, 640)


def even_round(x: float) -> int:
    """Round to the nearest even integer."""
    return int(2 * math.floor(x / 2 + 0.5))


def even_ceil(x: float) -> int:
    return int(2 * math.ceil(x / 2))


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    def to_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]

    @classmethod
    def from_seq(cls, seq: Sequence[float]) -> "Rect":
        x, y, w, h = (int(round(v)) for v in seq)
        return cls(x, y, w, h)


def effective_width(width: int, height: int) -> float:
    """Width the horizontal FOV applies to.

    Overwatch keeps the vertical view for screens wider than 16:9 (Hor+), so for ultrawide
    the FOV setting applies to a 16:9-equivalent width. For 16:9 or narrower, it's the width.
    """
    return min(float(width), height * 16.0 / 9.0)


def focal_length_px(width: int, height: int, fov_h_deg: float = DEFAULT_FOV) -> float:
    """Pinhole focal length in pixels: f = (W/2) / tan(FOV/2)."""
    return (effective_width(width, height) / 2.0) / math.tan(math.radians(fov_h_deg) / 2.0)


def coverage_deg(
    ref_resolution: Sequence[int] = REFERENCE_RESOLUTION,
    ref_size: Sequence[int] = REFERENCE_MAIN_SIZE,
    fov_h_deg: float = DEFAULT_FOV,
) -> tuple[float, float]:
    """Full view angles (horizontal, vertical) that the reference main region covers."""
    f = focal_length_px(ref_resolution[0], ref_resolution[1], fov_h_deg)
    ax = 2 * math.degrees(math.atan((ref_size[0] / 2) / f))
    ay = 2 * math.degrees(math.atan((ref_size[1] / 2) / f))
    return ax, ay


def angular_size_deg(pixels: float, focal_px: float) -> float:
    """Full angle covered by a centered span of `pixels`."""
    return 2 * math.degrees(math.atan((pixels / 2) / focal_px))


def main_source_rect(
    width: int,
    height: int,
    fov_h_deg: float = DEFAULT_FOV,
    ref_resolution: Sequence[int] = REFERENCE_RESOLUTION,
    ref_size: Sequence[int] = REFERENCE_MAIN_SIZE,
) -> Rect:
    """Centered main region on a `width`x`height` screen covering the reference view angle."""
    f = focal_length_px(width, height, fov_h_deg)
    cov_x, cov_y = coverage_deg(ref_resolution, ref_size, fov_h_deg)
    w = even_round(2 * f * math.tan(math.radians(cov_x) / 2))
    h = even_round(2 * f * math.tan(math.radians(cov_y) / 2))
    w = max(2, min(w, width - width % 2))
    h = max(2, min(h, height - height % 2))
    return Rect((width - w) // 2, (height - h) // 2, w, h)


def normalize_rect(rect: Rect, resolution: Sequence[int]) -> Rect:
    """Clamp a user-drawn rect into the screen and make its size even (encoders need even sizes)."""
    W, H = int(resolution[0]), int(resolution[1])
    x = max(0, min(rect.x, W - 2))
    y = max(0, min(rect.y, H - 2))
    w = max(2, min(rect.w, W - x))
    h = max(2, min(rect.h, H - y))
    w -= w % 2
    h -= h % 2
    return Rect(x, y, max(2, w), max(2, h))


@dataclass(frozen=True)
class Layout:
    original_resolution: tuple[int, int]
    fov_horizontal: float
    focal_px: float
    main_source: Rect
    main_frame: Rect
    ammo_source: Optional[Rect]
    ammo_frame: Optional[Rect]
    frame_size: tuple[int, int]

    def to_dict(self) -> dict:
        regions = {
            "main": {"frame_rect": self.main_frame.to_list(), "source_rect": self.main_source.to_list()},
        }
        if self.ammo_source is not None and self.ammo_frame is not None:
            regions["ammo"] = {
                "frame_rect": self.ammo_frame.to_list(),
                "source_rect": self.ammo_source.to_list(),
            }
        return {
            "original_resolution": list(self.original_resolution),
            "fov_horizontal": self.fov_horizontal,
            "focal_px": round(self.focal_px, 4),
            "frame_size": list(self.frame_size),
            "regions": regions,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Layout":
        res = tuple(int(v) for v in d["original_resolution"])
        regions = d["regions"]
        ammo = regions.get("ammo")
        return cls(
            original_resolution=(res[0], res[1]),
            fov_horizontal=float(d["fov_horizontal"]),
            focal_px=float(d["focal_px"]),
            main_source=Rect.from_seq(regions["main"]["source_rect"]),
            main_frame=Rect.from_seq(regions["main"]["frame_rect"]),
            ammo_source=Rect.from_seq(ammo["source_rect"]) if ammo else None,
            ammo_frame=Rect.from_seq(ammo["frame_rect"]) if ammo else None,
            frame_size=(int(d["frame_size"][0]), int(d["frame_size"][1])),
        )


def compute_layout(
    resolution: Sequence[int],
    ammo_source: Optional[Rect] = None,
    fov_h_deg: float = DEFAULT_FOV,
    ammo_margin: int = 0,
    ref_resolution: Sequence[int] = REFERENCE_RESOLUTION,
    ref_size: Sequence[int] = REFERENCE_MAIN_SIZE,
) -> Layout:
    W, H = int(resolution[0]), int(resolution[1])
    if W < 16 or H < 16:
        raise ValueError(f"invalid resolution {W}x{H}")
    main_src = main_source_rect(W, H, fov_h_deg, ref_resolution, ref_size)
    main_frame = Rect(0, 0, main_src.w, main_src.h)

    ammo_frame = None
    if ammo_source is not None:
        if ammo_source.x < 0 or ammo_source.y < 0 or ammo_source.right > W or ammo_source.bottom > H:
            raise ValueError(f"ammo region {ammo_source.to_list()} is outside the {W}x{H} screen")
        frame_w = even_ceil(max(main_src.w, ammo_source.w))
        ammo_frame = Rect(frame_w - ammo_source.w, main_src.h + int(ammo_margin), ammo_source.w, ammo_source.h)
        frame_h = even_ceil(ammo_frame.bottom)
    else:
        frame_w, frame_h = main_src.w, main_src.h

    return Layout(
        original_resolution=(W, H),
        fov_horizontal=float(fov_h_deg),
        focal_px=focal_length_px(W, H, fov_h_deg),
        main_source=main_src,
        main_frame=main_frame,
        ammo_source=ammo_source,
        ammo_frame=ammo_frame,
        frame_size=(frame_w, frame_h),
    )


def obs_crop(source: Rect, resolution: Sequence[int]) -> dict:
    """OBS scene-item crop values that leave exactly `source` visible."""
    W, H = int(resolution[0]), int(resolution[1])
    return {
        "cropLeft": source.x,
        "cropTop": source.y,
        "cropRight": W - source.right,
        "cropBottom": H - source.bottom,
    }


def resolution_key(resolution: Sequence[int]) -> str:
    return f"{int(resolution[0])}x{int(resolution[1])}"


def parse_resolution_key(key: str) -> tuple[int, int]:
    w, h = key.lower().split("x")
    return int(w), int(h)
