"""Frame-level preprocessing: duplicate detection and the static-HUD mask."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ow_aim.analysis.video import crop, downscale, iter_frames
from ow_aim.core.layout import Rect

# mean |diff| (0..255) on a 1/8-size image below which a frame is a repeat. Real repeats measure
# 0.00-0.03 (encoder noise); a 0.01 deg/frame view change already measures ~0.2.
DUP_MAD = 0.1


def tiny(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (max(8, w // 8), max(8, h // 8)), interpolation=cv2.INTER_AREA).astype(np.int16)


class DuplicateDetector:
    """OBS fills missed frames with a copy of the previous one; the game can also repeat frames when
    it renders slower than the recording rate. Either way such frames carry no new information."""

    def __init__(self, threshold: float = DUP_MAD):
        self.threshold = threshold
        self.prev: Optional[np.ndarray] = None
        self.last_mad = 0.0

    def is_duplicate(self, img: np.ndarray) -> bool:
        t = tiny(img)
        if self.prev is None:
            self.prev = t
            return False
        self.last_mad = float(np.mean(np.abs(t - self.prev)))
        self.prev = t
        return self.last_mad < self.threshold


# Parts of the main region that belong to the screen, not the world (normalised x, y in 0..1).
# Soldier: 76's rifle sits in the lower right; the bottom band holds HUD prompts (practice range
# keys etc.) and the nearby floor, which shifts a lot when walking. Finding the rifle from the
# video fails in matches (it bobs/sprints/reloads all the time), and when a wall has little
# texture the tracker then locks onto the rifle and reports "no rotation" (practice range 360:
# 149 deg measured).
WEAPON_PRIOR = [(0.55, 1.0), (0.58, 0.60), (0.66, 0.42), (0.80, 0.40), (1.0, 0.45), (1.0, 1.0)]
BOTTOM_BAND = 0.86


def screen_prior_mask(shape: tuple[int, int]) -> np.ndarray:
    """255 = world, 0 = weapon model / bottom band (fixed positions, any resolution)."""
    h, w = shape
    m = np.full((h, w), 255, np.uint8)
    poly = np.array([[int(x * (w - 1)), int(y * (h - 1))] for x, y in WEAPON_PRIOR], np.int32)
    cv2.fillPoly(m, [poly], 0)
    m[int(BOTTOM_BAND * h):, :] = 0
    return cv2.erode(m, np.ones((5, 5), np.uint8))  # a little margin for weapon bob


def crosshair_mask(shape: tuple[int, int], center: tuple[float, float], radius: float) -> np.ndarray:
    m = np.full(shape, 255, np.uint8)
    cv2.circle(m, (int(round(center[0])), int(round(center[1]))), int(round(radius)), 0, -1)
    return m


def static_mask(
    video: Path | str,
    region: Rect,
    scale: float,
    center: tuple[float, float],
    max_samples: int = 400,
    fallback_every: int = 30,
) -> tuple[np.ndarray, dict]:
    """255 = usable for motion, 0 = HUD / weapon / crosshair (stays put while the view moves).

    Compares frames far apart in time (keyframes): wherever the view changed but a pixel did not,
    that pixel belongs to something attached to the screen.
    """
    samples: list[np.ndarray] = []
    for fr in iter_frames(video, keyframes_only=True):
        samples.append(downscale(crop(fr.gray, region), scale))
        if len(samples) >= max_samples:
            break
    source = "keyframes"
    if len(samples) < 12:
        samples = []
        source = "sampled"
        for fr in iter_frames(video):
            if fr.index % fallback_every == 0:
                samples.append(downscale(crop(fr.gray, region), scale))
                if len(samples) >= max_samples:
                    break
    h, w = samples[0].shape if samples else (round(region.h * scale), round(region.w * scale))
    radius = max(6.0, 0.035 * min(h, w))
    base = np.minimum(crosshair_mask((h, w), center, radius), screen_prior_mask((h, w)))
    if len(samples) < 3:
        return base, {"source": source, "samples": len(samples), "pairs": 0, "masked_ratio": float(np.mean(base == 0))}

    still = np.zeros((h, w), np.float32)
    pairs = 0
    for a, b in zip(samples[:-1], samples[1:]):
        d = cv2.absdiff(cv2.GaussianBlur(a, (5, 5), 0), cv2.GaussianBlur(b, (5, 5), 0))
        if float(d.mean()) < 10:  # view barely changed -> says nothing about the HUD
            continue
        still += (d < 6).astype(np.float32)
        pairs += 1
    mask = base
    if pairs >= 3:
        frac = still / pairs
        hud = (frac > 0.6).astype(np.uint8)
        hud = cv2.morphologyEx(hud, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        hud = cv2.dilate(hud, np.ones((7, 7), np.uint8))
        mask = np.where(hud > 0, 0, base).astype(np.uint8)
    return mask, {"source": source, "samples": len(samples), "pairs": pairs, "masked_ratio": float(np.mean(mask == 0))}
