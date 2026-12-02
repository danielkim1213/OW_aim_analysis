"""Stage G: enemies from Overwatch's red enemy outline (no training, no hero identification).

Per new frame (main region, half resolution):
  1. red mask (outline colour; allies are cyan)
  2. drop static red (own weapon decals), solid streaks (tracers / trails), tiny specks
  3. group nearby red pixels into objects; wide-short groups are name + health bars above an enemy
  4. body = outline bounding box; head = top of the outline (refined later with headshot samples)

Output per frame: list of enemies with body box, head point and outline pixel count, in
main-region pixels (full resolution).
"""

from __future__ import annotations

import gzip
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from ow_aim.analysis.recording import Recording
from ow_aim.analysis.video import iter_frames
from ow_aim.core.layout import Rect

ENEMIES_VERSION = 3
MODEL_EVERY = 1 / 30  # the trained model runs ~30 times a second of footage (outline method: every new frame);
# EnemyTrack.at() picks the nearest of these, so any moment is at most ~17 ms from a detection


def model_cell(t: float, every: float = MODEL_EVERY) -> int:
    """Which 1/30-s slot of the recording a frame falls in. The model sees the first new frame of
    every slot: the same frames however the recording is cut into work pieces."""
    return int(math.floor(t / every + 1e-6))


def first_per_cell(ts: list[float], dets: list, every: float = MODEL_EVERY) -> tuple[list[float], list]:
    """Sorted by time, one detection per slot (the earliest). Two work pieces can both pick the
    frame at their shared border; this keeps one."""
    order = sorted(range(len(ts)), key=lambda i: ts[i])
    out_t: list[float] = []
    out_d: list = []
    last = None
    for i in order:
        c = model_cell(ts[i], every)
        if c == last:
            continue
        last = c
        out_t.append(float(ts[i]))
        out_d.append(dets[i])
    return out_t, out_d


def current_detector() -> tuple[Optional[str], str]:
    """(model file or None, detector id). The trained model is used once it does at least as well
    as the outline method (decided after training, see training.evaluate.should_use)."""
    env = os.environ.get("OW_AIM_ENEMY_MODEL", "")
    if env == "0":
        return None, "outline"
    from ow_aim.analysis.enemy_model import model_id, model_info, model_path

    p = model_path()
    if p is None or (env != "1" and model_info().get("use") is False):
        return None, "outline"
    return str(p), model_id()


@dataclass
class OutlineColor:
    """HSV range of the enemy outline (OpenCV hue 0..180). Default: Overwatch's default red."""

    hue_lo: int = 172  # wraps around 0
    hue_hi: int = 6
    sat_min: int = 150
    val_min: int = 140

    def mask(self, hsv: np.ndarray) -> np.ndarray:
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        if self.hue_lo > self.hue_hi:
            hue = (h >= self.hue_lo) | (h <= self.hue_hi)
        else:
            hue = (h >= self.hue_lo) & (h <= self.hue_hi)
        return (hue & (s >= self.sat_min) & (v >= self.val_min)).astype(np.uint8)


@dataclass
class DetectParams:
    scale: float = 0.5
    min_pixels: int = 10  # red outline pixels (half res)
    min_height: int = 6
    max_fill: float = 0.35  # red share of the convex hull: an outline encloses empty space, signs/curbs don't
    min_outline_px: int = 25  # an unconfirmed (no health bar) outline must be at least this big
    group_px: int = 5  # outline gaps bridged when grouping (half res)
    bar_aspect: float = 3.0  # wider than tall by this -> name / health bar
    bar_max_h: int = 5  # health bars / names are thin (half res); curbs and signs are not


def red_static_mask(video: Path | str, region: Rect, color: OutlineColor, scale: float, samples: int = 200) -> np.ndarray:
    """Red pixels that stay put on screen across distant keyframes (weapon decals, HUD) -> 0."""
    acc = None
    n = 0
    for fr in iter_frames(video, keyframes_only=True, color_rects=[region]):
        small = cv2.resize(fr.crops[0], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        m = color.mask(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)).astype(np.float32)
        acc = m if acc is None else acc + m
        n += 1
        if n >= samples:
            break
    if acc is None or n < 10:
        return None
    static = (acc / n) > 0.5
    static = cv2.dilate(static.astype(np.uint8), np.ones((5, 5), np.uint8))
    return np.where(static > 0, 0, 255).astype(np.uint8)


def detect(bgr_main: np.ndarray, color: OutlineColor, p: DetectParams, static: Optional[np.ndarray]) -> list[dict]:
    s = p.scale
    small = cv2.resize(bgr_main, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    m = color.mask(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    if static is not None:
        m &= (static > 0).astype(np.uint8)
    if int(m.sum()) < p.min_pixels:
        return []
    # 1) name / segmented health bars: thin horizontal structures (found first so they don't merge with bodies)
    hor = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
    nb, labb, statsb, _ = cv2.connectedComponentsWithStats(hor, 8)
    bars = []
    bar_mask = np.zeros_like(m)
    for i in range(1, nb):
        x, y, w, h, _a = statsb[i]
        if w >= p.bar_aspect * h and h <= p.bar_max_h and w >= 8:
            bars.append((x, y, w, h))
            bar_mask[labb == i] = 1
    body_mask = m & (1 - bar_mask)
    # 2) bodies: group outline pieces
    grouped = cv2.dilate(body_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.group_px, p.group_px)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(grouped, 8)
    eroded = cv2.erode(body_mask, np.ones((2, 2), np.uint8))
    m = body_mask
    candidates = []
    for i in range(1, n):
        x, y, w, h, _area = stats[i]
        sel = lab[y : y + h, x : x + w] == i
        comp = sel & (m[y : y + h, x : x + w] > 0)
        px = int(comp.sum())
        if px < p.min_pixels:
            continue
        if h < p.min_height:
            continue
        ys, xs = np.nonzero(comp)
        pts = np.stack([xs, ys], axis=1).astype(np.int32)
        hull_area = max(1.0, cv2.contourArea(cv2.convexHull(pts)))
        rw, rh = cv2.minAreaRect(pts)[1]
        elong = max(rw, rh) / max(1.0, min(rw, rh))
        survive = float((eroded[y : y + h, x : x + w][comp] > 0).mean())  # thick parts survive erosion
        if elong >= 6.0 or (survive > 0.6 and px / hull_area > 0.5):
            continue  # streak (tracer / trail) or a solid red thing (sign, effect)
        outline_like = px / hull_area < p.max_fill and survive < 0.6
        top = int(ys.min())
        band = ys <= top + max(2, int(0.18 * h))
        candidates.append({
            "box": [x, y, w, h],
            "head": [float(np.median(xs[band])) + x, top + y + max(1.0, 0.09 * h)],
            "px": px,
            "bar": False,
            "outline": bool(outline_like),
        })
    # an enemy name/health bar right above confirms a candidate
    used_bars = set()
    for k, (bx, by, bw, bh) in enumerate(bars):
        bcx = bx + bw / 2
        below = [
            c for c in candidates
            if abs((c["box"][0] + c["box"][2] / 2) - bcx) < max(bw, c["box"][2]) and -bh <= c["box"][1] - (by + bh) < 2.5 * bw
        ]
        if below:
            max(below, key=lambda c: c["px"])["bar"] = True
            used_bars.add(k)
    for c in candidates:
        c["conf"] = 1.0 if c["bar"] else (0.7 if (c["outline"] and c["px"] >= p.min_outline_px) else 0.3)
    bodies = candidates
    # bars with nothing recognisable below: enemy is there but its outline is hidden
    for k, (bx, by, bw, bh) in enumerate(bars):
        if k in used_bars or bw < 3 * p.min_height:
            continue
        bcx = bx + bw / 2
        bodies.append({"box": [bx, by + bh, bw, bw], "head": [bcx, by + bh + 0.25 * bw], "px": 0, "bar": True,
                       "marker_only": True, "conf": 0.5})
    inv = 1.0 / s
    out = []
    for b in bodies:
        x, y, w, h = b["box"]
        out.append({
            "box": [x * inv, y * inv, w * inv, h * inv],
            "head": [b["head"][0] * inv, b["head"][1] * inv],
            "px": b["px"],
            "bar": b["bar"],
            "marker_only": b.get("marker_only", False),
            "conf": b["conf"],
        })
    return out


# --------------------------------------------------------------------------- per-chunk worker
@dataclass
class EnemyJob:
    video: str
    start: float
    end: float
    main: tuple[int, int, int, int]
    times: np.ndarray  # timestamps of new frames to process in this chunk
    color: OutlineColor
    params: DetectParams
    static: Optional[np.ndarray]
    model: Optional[str] = None
    every: float = 0.0


class EnemyProcessor:
    """Per-frame stage G: enemies on frames with new content (trained model, else the outline method)."""

    def __init__(self, color: OutlineColor, params: DetectParams, static: Optional[np.ndarray],
                 model: Optional[str] = None, every: float = 0.0):
        self.color, self.params, self.static = color, params, static
        self.model_file, self.every = model, every
        self._model = None
        self.t: list[float] = []
        self.det: list[list[dict]] = []

    def wants(self, t: float) -> bool:
        """False when this frame is skipped (the model runs at a fixed rate, see MODEL_EVERY)."""
        return not (self.every and self.t and t - self.t[-1] < self.every - 1e-6)

    def feed(self, t: float, main_bgr: np.ndarray) -> None:
        if not self.wants(t):
            return
        self.t.append(t)
        if self.model_file:
            if self._model is None:
                from ow_aim.analysis.enemy_model import EnemyModel

                self._model = EnemyModel(Path(self.model_file), threads=1)
            self.det.append(self._model.detect(main_bgr))
        else:
            self.det.append(detect(main_bgr, self.color, self.params, self.static))

    def result(self) -> dict:
        return {"t": self.t, "det": self.det}


def run_enemy_chunk(job: EnemyJob) -> dict:
    cv2.setNumThreads(1)
    main = Rect(*job.main)
    wanted = set(np.round(job.times, 4).tolist())
    proc = EnemyProcessor(job.color, job.params, job.static, job.model, job.every)
    for fr in iter_frames(job.video, start_s=max(0.0, job.start - 0.05), threads=1):
        if fr.t >= job.end - 1e-6:
            break
        if fr.t < job.start - 1e-6 or round(fr.t, 4) not in wanted or not proc.wants(fr.t):
            continue
        proc.feed(fr.t, fr.region_bgr(main))
    return {"start": job.start, **proc.result()}


def assemble_enemies(parts: list[dict], info: dict) -> "EnemyTrack":
    parts = sorted(parts, key=lambda d: d["start"])
    t = [x for p in parts for x in p["t"]]
    det = [x for p in parts for x in p["det"]]
    return EnemyTrack(t, det, {
        "version": ENEMIES_VERSION,
        "frames": len(t),
        "frames_with_enemy": sum(1 for d in det if d),
        **info,
    })


@dataclass
class EnemyTrack:
    t: list[float]
    det: list[list[dict]]  # per processed (new) frame
    info: dict = field(default_factory=dict)
    _ta: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    def to_json(self) -> dict:
        return {"version": ENEMIES_VERSION, "t": self.t, "det": self.det, "info": self.info}

    @classmethod
    def from_json(cls, d: dict) -> "EnemyTrack":
        return cls(d["t"], d["det"], d.get("info", {}))

    def at(self, t: float, max_gap: float = 0.05) -> list[dict]:
        """Detections of the processed frame nearest to t (none if the nearest is > max_gap away)."""
        if not self.t:
            return []
        if self._ta is None or len(self._ta) != len(self.t):
            self._ta = np.asarray(self.t)
        i = int(np.searchsorted(self._ta, t))
        cands = [j for j in (i - 1, i) if 0 <= j < len(self._ta)]
        j = min(cands, key=lambda k: abs(self._ta[k] - t))
        return self.det[j] if abs(self._ta[j] - t) <= max_gap else []

    @property
    def detector(self) -> str:
        return self.info.get("detector", "outline")


def _decode_piece(args) -> tuple[list[float], Optional[np.ndarray]]:
    """Worker process: the frames of one short piece the model should see, as one array."""
    video, a, b, wanted, main, every = args
    import cv2

    cv2.setNumThreads(1)
    r = Rect(*main)
    ts: list[float] = []
    crops: list[np.ndarray] = []
    prev = None  # slot of the previous new frame
    for fr in iter_frames(video, start_s=a, threads=1):
        if fr.t >= b - 1e-6:
            break
        if round(fr.t, 4) not in wanted:
            continue
        c = model_cell(fr.t, every)
        if c == prev:
            continue
        prev = c
        ts.append(float(fr.t))
        crops.append(fr.region_bgr(r))
    return ts, (np.stack(crops) if crops else None)


def _detect_gpu(rec: Recording, new_times: np.ndarray, spans, progress, batch: int = 16,
                decoders: int = 4, piece_s: float = 2.0) -> tuple[list, list]:
    """Decoding in a few worker processes (each with the graphics-card decoder), the model in this
    one on batches of their frames. Separate processes: decoder threads here would hold up the
    model (measured: ~10 ms a frame instead of ~6)."""
    from concurrent.futures import ProcessPoolExecutor

    from ow_aim.analysis.enemy_model import TorchEnemyModel
    from ow_aim.analysis.windows import split_spans

    model = TorchEnemyModel()
    main = rec.main_rect
    spans = spans if spans is not None else [(0.0, rec.duration_s or 1e9)]
    pieces = split_spans(spans, piece_s)
    total = sum(b - a for a, b in pieces) or 1.0
    jobs = []
    for a, b in pieces:
        wanted = set(np.round(new_times[(new_times >= a - 1e-6) & (new_times < b - 1e-6)], 4).tolist())
        if wanted:
            jobs.append((str(rec.video), a, b, wanted, (main.x, main.y, main.w, main.h), MODEL_EVERY))
    out_t: list[float] = []
    out_d: list[list[dict]] = []
    done = 0.0
    with ProcessPoolExecutor(max_workers=max(1, min(decoders, len(jobs)))) as ex:
        for (ts, arr), job in zip(ex.map(_decode_piece, jobs), jobs):  # in order, decoded ahead
            if arr is not None:
                out_d.extend(model.detect_batch(list(arr)))
                out_t.extend(ts)
            done += job[2] - job[1]
            progress(min(0.99, done / total), "적 찾는 중… (그래픽카드)")
    return first_per_cell(out_t, out_d)


def detect_enemies(
    rec: Recording,
    new_times: np.ndarray,
    color: Optional[OutlineColor] = None,
    params: Optional[DetectParams] = None,
    workers: Optional[int] = None,
    chunk_s: float = 30.0,
    progress: Callable[[float, str], None] = lambda f, m: None,
    spans: Optional[list[tuple[float, float]]] = None,
) -> EnemyTrack:
    t0 = time.time()
    color = color or OutlineColor()
    params = params or DetectParams()
    main = rec.main_rect
    model, detector = current_detector()
    every = MODEL_EVERY if model else 0.0
    progress(0.0, "적 찾는 중…")
    if model:
        from ow_aim.analysis.enemy_model import gpu_ready

        if gpu_ready():
            t, det = _detect_gpu(rec, new_times, spans, progress)
            return EnemyTrack(t, det, {
                "version": ENEMIES_VERSION, "frames": len(t), "frames_with_enemy": sum(1 for d in det if d),
                "seconds": round(time.time() - t0, 1), "detector": detector, "device": "gpu",
            })
    static = None if model else red_static_mask(rec.video, main, color, params.scale)
    duration = rec.duration_s or (float(new_times[-1]) + 1 if len(new_times) else 0)
    if spans is not None:
        from ow_aim.analysis.windows import split_spans

        bounds = split_spans(spans, chunk_s)  # decode only inside the firing windows
    else:
        n_chunks = max(1, math.ceil(duration / chunk_s))
        bounds = [(i * chunk_s, (i + 1) * chunk_s if i < n_chunks - 1 else math.inf) for i in range(n_chunks)]
    jobs = []
    for s, e in bounds:
        ts = new_times[(new_times >= s - 1e-6) & (new_times < e - 1e-6)]
        if len(ts):
            jobs.append(EnemyJob(str(rec.video), s, e, (main.x, main.y, main.w, main.h), ts, color, params, static, model, every))
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 4) - 2, 12))
    parts = []
    if workers == 1 or len(jobs) <= 1:
        for j in jobs:
            parts.append(run_enemy_chunk(j))
            progress(len(parts) / max(1, len(jobs)), f"적 찾는 중… {len(parts)}/{len(jobs)}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for f in as_completed([ex.submit(run_enemy_chunk, j) for j in jobs]):
                parts.append(f.result())
                progress(len(parts) / len(jobs), f"적 찾는 중… {len(parts)}/{len(jobs)}")
    return assemble_enemies(parts, {
        "seconds": round(time.time() - t0, 1),
        "detector": detector,
        "static_masked": None if static is None else float(np.mean(static == 0)),
    })


def enemies_cache_path(rec: Recording) -> Path:
    return rec.analysis_dir / "enemies.json.gz"


def save_enemies(track: EnemyTrack, path: Path) -> None:
    def rnd(d):
        return {k: ([round(float(v), 1) for v in val] if isinstance(val, list) else val) for k, val in d.items()}

    data = track.to_json()
    data["t"] = [round(x, 4) for x in data["t"]]
    data["det"] = [[rnd(e) for e in frame] for frame in data["det"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(data, f, separators=(",", ":"))


def load_enemies(path: Path) -> EnemyTrack:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return EnemyTrack.from_json(json.load(f))
