"""Synthetic recordings with known aim movement, for validating the analysis.

Renders a procedural 360° world (equirectangular texture) through the same pinhole camera the
real recordings use, along a known yaw/pitch path. Optional HUD overlay (crosshair + weapon
blob) and OBS-style duplicated frames make it look like the real thing to the estimator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ow_aim.analysis.recording import Camera


def make_world(width: int = 4096, height: int = 2048, seed: int = 1) -> np.ndarray:
    """Textured panorama with plenty of corners at many scales."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width), np.float32)
    for octave, amp in ((16, 0.5), (64, 0.3), (256, 0.2)):
        small = rng.random((max(2, height // (height // octave)), octave * 2)).astype(np.float32)
        img += amp * cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    img = (img - img.min()) / (img.max() - img.min()) * 160 + 40
    out = img.astype(np.uint8)
    for _ in range(2500):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        w, h = int(rng.integers(6, 60)), int(rng.integers(6, 60))
        c = int(rng.integers(0, 256))
        if rng.random() < 0.5:
            cv2.rectangle(out, (x, y), (x + w, y + h), c, -1)
        else:
            cv2.circle(out, (x, y), max(3, w // 3), c, -1)
    # wrap seam
    out[:, -8:] = out[:, :8]
    return out


@dataclass
class Path:
    t: np.ndarray  # seconds
    yaw: np.ndarray  # absolute degrees (+ = right)
    pitch: np.ndarray  # absolute degrees (+ = up)


def aim_path(fps: float, seconds: float, kind: str = "mixed", seed: int = 0) -> Path:
    n = int(round(fps * seconds))
    t = np.arange(n) / fps
    rng = np.random.default_rng(seed)
    if kind == "turn360":
        yaw = 360.0 * np.clip(t / seconds, 0, 1)
        pitch = np.zeros(n)
    elif kind == "mixed":
        # smooth tracking + a few fast flicks (minimum-jerk profiles), like real play
        yaw = 12 * np.sin(2 * np.pi * 0.4 * t) + 4 * np.sin(2 * np.pi * 1.3 * t + 1)
        pitch = 4 * np.sin(2 * np.pi * 0.3 * t + 0.5)
        for start in np.arange(0.5, seconds - 0.3, 1.1):
            amp = float(rng.uniform(-70, 70))
            dur = float(rng.uniform(0.09, 0.18))
            s = np.clip((t - start) / dur, 0, 1)
            yaw = yaw + amp * (10 * s**3 - 15 * s**4 + 6 * s**5)
            pitch = pitch + float(rng.uniform(-8, 8)) * (10 * s**3 - 15 * s**4 + 6 * s**5)
    else:
        raise ValueError(kind)
    return Path(t, yaw, pitch)


class Renderer:
    def __init__(self, world: np.ndarray, cam: Camera, size: tuple[int, int], room: Optional[float] = None):
        self.world = world
        self.room = room
        self.cam = cam
        w, h = size
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        d = np.stack([(xs - cam.cx) / cam.focal_px, (ys - cam.cy) / cam.focal_px, np.ones_like(xs)], axis=-1)
        self.rays = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
        self.size = size

    def render(self, yaw_deg: float, pitch_deg: float, pos=None) -> np.ndarray:
        yw, pt = math.radians(yaw_deg), math.radians(pitch_deg)
        # camera -> world: first pitch about camera x (up = positive), then yaw about world vertical
        Rx = np.array([[1, 0, 0], [0, math.cos(pt), -math.sin(pt)], [0, math.sin(pt), math.cos(pt)]])  # + = look up (y is down)
        Ry = np.array([[math.cos(yw), 0, math.sin(yw)], [0, 1, 0], [-math.sin(yw), 0, math.cos(yw)]])
        dw = self.rays @ (Ry @ Rx).T
        if self.room is not None and pos is not None:
            # walls of a box (half-size `room`) textured as seen from its center -> real parallax
            p = np.asarray(pos, dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                tx = (np.sign(dw) * self.room - p) / dw
            tx[~np.isfinite(tx)] = np.inf
            tx[tx <= 0] = np.inf
            dist = tx.min(axis=1)
            dw = p + dw * dist[:, None]
            dw /= np.linalg.norm(dw, axis=1, keepdims=True)
        lon = np.arctan2(dw[:, 0], dw[:, 2])  # + = right
        lat = np.arcsin(np.clip(-dw[:, 1], -1, 1))  # + = up (y is down)
        H, W = self.world.shape
        mx = ((lon / (2 * np.pi)) % 1.0) * W
        my = (0.5 - lat / np.pi) * H
        w, h = self.size
        return cv2.remap(
            self.world,
            mx.reshape(h, w).astype(np.float32),
            my.reshape(h, w).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )


def draw_hud(img: np.ndarray, cam: Camera) -> np.ndarray:
    out = img.copy()
    c = (int(round(cam.cx)), int(round(cam.cy)))
    cv2.circle(out, c, 4, 255, 1)
    h, w = out.shape[:2]
    pts = np.array([[int(w * 0.72), h], [int(w * 0.80), int(h * 0.70)], [int(w * 0.92), int(h * 0.66)], [w, int(h * 0.75)], [w, h]])
    cv2.fillPoly(out, [pts], 70)
    cv2.rectangle(out, (int(w * 0.82), int(h * 0.80)), (int(w * 0.88), int(h * 0.86)), 200, -1)
    return out


def duplicate_mask(n: int, ratio: float, seed: int = 0) -> np.ndarray:
    """Which frames OBS replaced by a copy of the previous one."""
    rng = np.random.default_rng(seed)
    dup = rng.random(n) < ratio
    dup[0] = False
    return dup


def render_sequence(
    path: Path, cam: Camera, size: tuple[int, int], world: Optional[np.ndarray] = None, hud: bool = True,
    dup_ratio: float = 0.0, seed: int = 0,
):
    """Yield (frame, is_duplicate) like a real recording would contain."""
    r = Renderer(world if world is not None else make_world(seed=seed + 1), cam, size)
    dup = duplicate_mask(len(path.t), dup_ratio, seed)
    last = None
    for i in range(len(path.t)):
        if dup[i] and last is not None:
            yield last, True
            continue
        img = r.render(float(path.yaw[i]), float(path.pitch[i]))
        if hud:
            img = draw_hud(img, cam)
        last = img
        yield img, False
