"""Stage C/D signals from the HUD: ammo counter states and the hitmarker around the crosshair.

Per frame we measure
  - hitmarker strength: contrast of thin white (or red = headshot) lines along the 4 diagonals
    around the crosshair (Overwatch's hit "X"); the crosshair itself is horizontal/vertical
  - HUD level: brightness of the static max-ammo glyphs (dim = dead / killcam)
  - ammo zone segments: runs of frames whose current-ammo glyphs look the same; each segment is
    read once with OCR (expensive part only runs when the number may have changed)
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ow_aim.analysis.video import crop, iter_frames
from ow_aim.core.layout import Rect

TOPHAT_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))


# --------------------------------------------------------------------------- ammo zone geometry
@dataclass(frozen=True)
class AmmoGeometry:
    """Positions inside the ammo rect (recorded-frame pixels) at the HUD's resting position.

    Overwatch's HUD sways a few pixels when the player moves/jumps/gets hit, so every frame is
    re-aligned by matching `template` (white strokes of the static max-ammo number).
    """

    current: tuple[int, int, int, int]  # x, y, w, h of the current-ammo digits zone
    maximum: tuple[int, int, int, int]  # zone of the static max-ammo glyphs
    template: Optional[np.ndarray] = None  # float32 white-stroke image of `maximum`

    def to_dict(self) -> dict:
        return {"current": [int(v) for v in self.current], "maximum": [int(v) for v in self.maximum]}

    def align(self, strokes: np.ndarray) -> tuple[int, int, float]:
        """(dx, dy, score) of the HUD in this frame relative to the resting position."""
        if self.template is None:
            return 0, 0, 1.0
        res = cv2.matchTemplate(strokes.astype(np.float32), self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        return loc[0] - self.maximum[0], loc[1] - self.maximum[1], float(score)


def white_strokes(gray: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, TOPHAT_KERNEL)


def shifted(r: tuple[int, int, int, int], dx: int, dy: int, shape) -> Optional[tuple[int, int, int, int]]:
    x, y, w, h = r[0] + dx, r[1] + dy, r[2], r[3]
    H, W = shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 - x0 < w * 0.8 or y1 - y0 < h * 0.8:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def locate_ammo_geometry(video: Path | str, ammo: Rect, samples: int = 120) -> AmmoGeometry:
    """Find the static max-ammo glyphs (always lit) and put the current-ammo zone left of them."""
    maps, strokes = [], []
    for fr in iter_frames(video, keyframes_only=True):
        th = white_strokes(crop(fr.gray, ammo))
        if th.max() >= 60:
            maps.append(th > 0.45 * th.max())
            strokes.append(th.astype(np.float32))
        if len(maps) >= samples:
            break
    h, w = ammo.h, ammo.w
    fallback = AmmoGeometry(current=(int(w * 0.22), 0, int(w * 0.28), h), maximum=(int(w * 0.56), 0, int(w * 0.20), h))
    if len(maps) < 8:
        return fallback
    # most frames show the HUD at rest, so the per-pixel median is sharp there
    static = np.mean(maps, axis=0) > 0.6
    n, lab, stats, _ = cv2.connectedComponentsWithStats(static.astype(np.uint8), 8)
    # glyph-like components: tall enough, not touching the left border (hero icon)
    comps = [
        stats[i] for i in range(1, n)
        if stats[i][3] >= h * 0.12 and stats[i][0] > w * 0.15 and stats[i][2] <= w * 0.25
    ]
    if not comps:
        return fallback
    comps.sort(key=lambda s: s[0])
    rightmost = comps[-1]
    group = [c for c in comps if c[0] >= rightmost[0] - rightmost[2] * 3.2]  # the max-ammo number
    x0 = min(c[0] for c in group)
    x1 = max(c[0] + c[2] for c in group)
    y0 = min(c[1] for c in group)
    y1 = max(c[1] + c[3] for c in group)
    gh = y1 - y0
    glyph_w = max(c[2] for c in group)
    pad = max(2, gh // 6)
    cur_x1 = max(0, x0 - int(round(glyph_w * 1.2)))  # leave the separator "|" out
    cur_x0 = max(0, cur_x1 - int(glyph_w * 2.7))
    maximum = (int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(w, x1 + pad) - max(0, x0 - pad)), int(min(h, gh + 2 * pad)))
    med = np.median(np.stack(strokes), axis=0).astype(np.float32)
    template = sub(med, maximum).copy()
    # refine the template once with frames aligned to it (sharper when the HUD sways a lot)
    geo0 = AmmoGeometry(current=(0, 0, 1, 1), maximum=maximum, template=template)
    acc, cnt = np.zeros_like(template), 0
    for s in strokes:
        dx, dy, score = geo0.align(s)
        r = shifted(maximum, dx, dy, s.shape)
        if score > 0.6 and r is not None and (r[2], r[3]) == (maximum[2], maximum[3]):
            acc += sub(s, r)
            cnt += 1
    if cnt >= 5:
        template = acc / cnt
    return AmmoGeometry(
        current=(int(cur_x0), int(max(0, y0 - pad)), int(cur_x1 - cur_x0), int(min(h, gh + 2 * pad))),
        maximum=maximum,
        template=template,
    )


def sub(img: np.ndarray, r: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = r
    return img[y : y + h, x : x + w]


# --------------------------------------------------------------------------- OCR
class DigitReader:
    """Reads the current-ammo number from the cleaned zone image (RapidOCR, recognition only)."""

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR

        # one thread: we already run one worker process per core
        self.engine = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
        self.cache: dict[bytes, tuple[Optional[int], float]] = {}

    @staticmethod
    def prepare(zone_gray: np.ndarray) -> Optional[np.ndarray]:
        th = white_strokes(zone_gray)
        m = int(th.max())
        if m < 30:
            return None
        b = (th.astype(np.float32) / m > 0.45).astype(np.uint8) * 255
        img = cv2.copyMakeBorder(255 - b, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        return cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    def read(self, zone_gray: np.ndarray) -> tuple[Optional[int], float]:
        img = self.prepare(zone_gray)
        if img is None:
            return None, 0.0
        key = hashlib.blake2b(cv2.resize(img, (48, 24), interpolation=cv2.INTER_AREA).tobytes(), digest_size=12).digest()
        if key in self.cache:
            return self.cache[key]
        res, _ = self.engine(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False, use_rec=True)
        text, conf = (res[0][0], float(res[0][1])) if res else ("", 0.0)
        text = text.translate(str.maketrans({"。": "0", "o": "0", "O": "0", "D": "0", "°": "0", "l": "1", "I": "1"}))
        digits = "".join(ch for ch in text if ch.isdigit())
        val = int(digits) if digits and len(digits) <= 3 else None
        out = (val, conf if val is not None else 0.0)
        self.cache[key] = out
        return out


# --------------------------------------------------------------------------- hitmarker
HUD_VERSION = 2  # 2: + elimination skull at the crosshair (hm_kill)


class HitmarkerProbe:
    """Contrast of the 4 diagonal arms of Overwatch's hit 'X' around the crosshair.

    Body hit: white X, arms ~10-44 px from the center (1080p). Headshot: a larger pink-red X whose
    arms reach past 60 px. Radii scale with the focal length for other resolutions.
    """

    WHITE_BAND = (10, 44)
    RED_BAND = (30, 62)
    KILL_DISK = (5, 22)  # the elimination skull fills the crosshair's surroundings with pink

    def __init__(self, cx: float, cy: float, scale: float = 1.0, offset: int = 4):
        self.white_band = tuple(int(round(v * scale)) for v in self.WHITE_BAND)
        self.red_band = tuple(int(round(v * scale)) for v in self.RED_BAND)
        self.offset = max(3, int(round(offset * scale)))
        self.half = max(self.white_band[1], self.red_band[1]) + self.offset + 3
        self.x0 = int(round(cx)) - self.half
        self.y0 = int(round(cy)) - self.half
        self.white = self._arms(*self.white_band)
        self.red = self._arms(*self.red_band)
        r0, r1 = (max(1, int(round(v * scale))) for v in self.KILL_DISK)
        yy, xx = np.mgrid[-r1 : r1 + 1, -r1 : r1 + 1]
        d = np.hypot(xx, yy)
        self.kill_r = r1
        self.kill_ring = (d <= r1) & (d >= r0)

    def _arms(self, r0: int, r1: int):
        c = self.half
        lines, offs1, offs2 = [], [], []
        for ang in (45, 135, 225, 315):
            th = math.radians(ang)
            d = np.array([math.cos(th), math.sin(th)])
            n = np.array([-d[1], d[0]])
            r = np.arange(r0, r1 + 1, dtype=np.float64)[:, None]
            p = c + r * d
            lines.append(np.round(p).astype(int))
            offs1.append(np.round(p + self.offset * n).astype(int))
            offs2.append(np.round(p - self.offset * n).astype(int))
        return np.stack(lines), np.stack(offs1), np.stack(offs2)  # (4, nr, 2) as (x, y)

    def window(self, bgr_main: np.ndarray) -> np.ndarray:
        s = 2 * self.half + 1
        return bgr_main[self.y0 : self.y0 + s, self.x0 : self.x0 + s]

    def window_rect(self, main: Rect) -> Rect:
        """The probe window in recorded-frame coordinates."""
        s = 2 * self.half + 1
        return Rect(main.x + self.x0, main.y + self.y0, s, s)

    def measure(self, win: np.ndarray) -> tuple[float, float, float]:
        """(white X contrast, red X contrast, share of the centre covered by the pink kill skull)."""
        img = win.astype(np.int16)
        white = img.min(axis=2)
        red = img[:, :, 2] - np.maximum(img[:, :, 0], img[:, :, 1])

        def arms(ch, geo):
            lines, o1, o2 = geo
            ln = ch[lines[..., 1], lines[..., 0]].astype(np.float32)
            o = (ch[o1[..., 1], o1[..., 0]].astype(np.float32) + ch[o2[..., 1], o2[..., 0]]) / 2
            return (ln - o).mean(axis=1)  # per arm

        w = arms(white, self.white)
        r = arms(red, self.red)
        # median of the 4 arms: needs most of the X, tolerates one arm lost in a bright background
        c, k = self.half, self.kill_r
        disk = img[c - k : c + k + 1, c - k : c + k + 1]
        b, g, rr = disk[..., 0], disk[..., 1], disk[..., 2]
        pink = (rr >= 140) & (rr - g >= 70) & (rr - b >= 30)
        return float(np.sort(w)[1:3].mean()), float(np.sort(r)[1:3].mean()), float(pink[self.kill_ring].mean())


# --------------------------------------------------------------------------- per-chunk worker
@dataclass
class HudJob:
    video: str
    start: float
    end: float
    main: tuple[int, int, int, int]
    ammo: Optional[tuple[int, int, int, int]]
    geometry: Optional[AmmoGeometry]
    center: tuple[float, float]
    change_frac: float = 0.03
    align_min: float = 0.45
    probe_scale: float = 1.0  # focal_px / 1080p focal (hitmarker size scales with resolution)
    stride: int = 1  # look at every n-th frame (coarse ammo scan)
    hitmarker: bool = True  # False: ammo counter only (cheaper)
    min_read_frames: int = 4  # OCR only numbers shown this long; shorter ones are background flicker
    decode_threads: Optional[int] = 1


class HudProcessor:
    """Per-frame stage C+D signals: hitmarker strength, HUD level/sway, ammo-counter segments.

    Feed frames in order with feed(); result() reads each settled segment's number once (OCR).
    """

    def __init__(self, job: HudJob):
        self.job = job
        self.main = Rect(*job.main)
        self.ammo = Rect(*job.ammo) if job.ammo else None
        self.geo = job.geometry
        self.probe = HitmarkerProbe(*job.center, scale=job.probe_scale)
        self.window_rect = self.probe.window_rect(self.main)
        self.reader = DigitReader() if self.ammo is not None and self.geo else None
        self.ts, self.hw, self.hr, self.hk, self.lvl, self.sway = [], [], [], [], [], []
        self.segments: list[dict] = []
        self.ref_sig = None
        self.seg: Optional[dict] = None
        self.k = -1

    def feed(self, t: float, gray: np.ndarray, window_bgr: Optional[np.ndarray]) -> None:
        """window_bgr: colour crop of `window_rect` (only needed when job.hitmarker)."""
        job, geo = self.job, self.geo
        self.k += 1
        if self.k % job.stride:
            return
        w_s, r_s, k_s = self.probe.measure(window_bgr) if job.hitmarker and window_bgr is not None else (0.0, 0.0, 0.0)
        self.ts.append(t)
        self.hw.append(w_s)
        self.hr.append(r_s)
        self.hk.append(k_s)
        if self.reader is None:
            self.lvl.append(0.0)
            self.sway.append((0, 0))
            return
        ag = crop(gray, self.ammo)
        strokes = white_strokes(ag)
        dx, dy, score = geo.align(strokes)
        r_max = shifted(geo.maximum, dx, dy, ag.shape)
        r_cur = shifted(geo.current, dx, dy, ag.shape)
        visible = score >= job.align_min and r_max is not None and r_cur is not None
        self.lvl.append(float(sub(strokes, r_max).max()) if visible else 0.0)
        self.sway.append((dx, dy) if visible else (0, 0))
        if visible:
            zone = sub(ag, r_cur)
            th = sub(strokes, r_cur)
            mx = int(th.max())
        else:
            zone = sub(ag, geo.current)
            th = np.zeros((geo.current[3], geo.current[2]), np.uint8)
            mx = 0
        sig = th > max(30, 0.45 * mx) if mx >= 30 else np.zeros_like(th, bool)
        if self.ref_sig is not None and sig.shape != self.ref_sig.shape:
            self.ref_sig = None  # zone clipped at the border -> start a new segment
        if self.ref_sig is None or np.mean(sig != self.ref_sig) > job.change_frac:
            if self.seg is not None:
                self.segments.append(self.seg)
            self.seg = {"t": t, "i": len(self.ts) - 1, "n": 0, "samples": 0, "zone": zone.copy(), "blank": mx < 30}
            self.ref_sig = sig
        self.seg["n"] += job.stride  # frames this segment stands for
        self.seg["samples"] += 1
        if self.seg["samples"] == 2:
            self.seg["zone"] = zone.copy()  # a settled frame reads better than the first one

    def result(self) -> dict:
        job = self.job
        segments = self.segments + ([self.seg] if self.seg is not None else [])
        # OCR each settled number once; flickers stay unread
        out_segs = []
        for s in segments:
            val, conf = (None, 0.0)
            if self.reader is not None and not s["blank"] and s["samples"] >= 2 and s["n"] >= job.min_read_frames:
                val, conf = self.reader.read(s["zone"])
            out_segs.append({"t": s["t"], "n": s["n"], "value": val, "conf": conf, "blank": s["blank"]})
        return {
            "t": np.array(self.ts),
            "hm_white": np.array(self.hw, np.float32),
            "hm_red": np.array(self.hr, np.float32),
            "hm_kill": np.array(self.hk, np.float32),
            "hud_level": np.array(self.lvl, np.float32),
            "hud_sway": np.array(self.sway, np.int16).reshape(-1, 2),
            "segments": out_segs,
        }


def run_hud_chunk(job: HudJob) -> dict:
    cv2.setNumThreads(1)
    proc = HudProcessor(job)
    rects = [proc.window_rect] if job.hitmarker else None
    for fr in iter_frames(job.video, start_s=max(0.0, job.start - 0.25), color_rects=rects, threads=job.decode_threads):
        if fr.t >= job.end - 1e-6:
            break
        if fr.t < job.start - 1e-6:
            continue
        proc.feed(fr.t, fr.gray, fr.crops[0] if rects else None)
    return {"start": job.start, **proc.result()}
