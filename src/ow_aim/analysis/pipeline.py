"""Stage A+B: decode -> duplicate detection -> camera rotation per frame -> aim track.

Runs in parallel chunks (each worker seeks to its chunk, keeps one frame of overlap so the first
frame of the chunk has a predecessor). Results are cached in <video>.analysis/motion.npz.
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ow_aim.analysis.motion import MotionParams, OrientationTracker, RotationEstimator
from ow_aim.analysis.preprocess import DuplicateDetector, static_mask
from ow_aim.analysis.recording import Camera, Recording, load_recording
from ow_aim.analysis.video import crop, downscale, iter_frames
from ow_aim.core.layout import Rect

MOTION_VERSION = 4


@dataclass
class MotionResult:
    t: np.ndarray  # seconds, every decoded frame
    new: np.ndarray  # bool: frame carries new information (not a repeat)
    yaw_step: np.ndarray  # deg, camera frame, on new frames (0 on repeats)
    pitch_step: np.ndarray
    roll_step: np.ndarray
    ok: np.ndarray  # bool: rotation estimate succeeded
    inliers: np.ndarray
    tracked: np.ndarray  # tracked feature count (inliers / tracked = how well pure rotation explains the frame)
    mad: np.ndarray  # mean abs difference to previous frame (tiny image)
    yaw: np.ndarray = field(default=None)  # integrated world yaw (deg, unwrapped, starts at 0)
    pitch: np.ndarray = field(default=None)  # integrated world pitch (deg, starts at 0 = horizon guess)
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.t)

    def integrate(self) -> None:
        tr = OrientationTracker()
        yaw = np.zeros(len(self.t))
        pitch = np.zeros(len(self.t))
        from ow_aim.analysis.motion import MotionStep

        for i in range(len(self.t)):
            if self.new[i] and self.ok[i]:
                tr.apply(MotionStep(float(self.yaw_step[i]), float(self.pitch_step[i]), float(self.roll_step[i]), 0, 0, True))
            yaw[i], pitch[i] = tr.yaw, tr.pitch
        self.yaw, self.pitch = yaw, pitch

    # ---- derived ---------------------------------------------------------
    @property
    def quality(self) -> np.ndarray:
        """0..1 per frame: share of tracked points that fit a pure camera rotation.
        Low values = moving objects or the player walking close to walls (parallax)."""
        q = np.where(self.tracked > 0, self.inliers / np.maximum(self.tracked, 1), 0.0)
        return np.where(self.new & self.ok, q, np.where(self.new, 0.0, 1.0))

    def new_indices(self) -> np.ndarray:
        return np.flatnonzero(self.new)

    def angular_velocity(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(t, yaw_rate, pitch_rate) in deg/s at new frames, using the real time since the previous new frame."""
        idx = self.new_indices()
        t = self.t[idx]
        dt = np.diff(t, prepend=t[0] - (t[1] - t[0] if len(t) > 1 else 1 / 240))
        dt = np.clip(dt, 1e-4, None)
        return t, self.yaw_step[idx] / dt, self.pitch_step[idx] / dt

    # ---- io --------------------------------------------------------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            t=self.t, new=self.new, yaw_step=self.yaw_step, pitch_step=self.pitch_step, roll_step=self.roll_step,
            ok=self.ok, inliers=self.inliers, tracked=self.tracked, mad=self.mad, yaw=self.yaw, pitch=self.pitch,
            info=np.array(json.dumps(self.info)),
        )

    @classmethod
    def load(cls, path: Path) -> "MotionResult":
        z = np.load(path, allow_pickle=False)
        return cls(
            t=z["t"], new=z["new"], yaw_step=z["yaw_step"], pitch_step=z["pitch_step"], roll_step=z["roll_step"],
            ok=z["ok"], inliers=z["inliers"], tracked=z["tracked"] if "tracked" in z.files else np.zeros_like(z["inliers"]),
            mad=z["mad"], yaw=z["yaw"], pitch=z["pitch"],
            info=json.loads(str(z["info"])),
        )


# --------------------------------------------------------------------------- worker
@dataclass
class _Job:
    video: str
    start: float
    end: float  # exclusive (math.inf for last)
    region: tuple[int, int, int, int]
    scale: float
    cam: tuple[float, float, float]
    mask: Optional[np.ndarray]
    params: dict


class MotionProcessor:
    """Per-frame stage A+B: repeat detection + camera rotation. Feed frames in order."""

    WARMUP_S = 0.5  # decode this much before a chunk so its first frame has a predecessor

    def __init__(self, region: tuple[int, int, int, int], scale: float, cam: tuple[float, float, float],
                 mask: Optional[np.ndarray], params: dict):
        self.region = Rect(*region)
        self.scale = scale
        self.est = RotationEstimator(Camera(*cam), mask=mask, params=MotionParams(**params))
        self.dup = DuplicateDetector()
        self.prev_small: Optional[np.ndarray] = None
        self.ts, self.new, self.ys, self.ps, self.rs = [], [], [], [], []
        self.ok, self.inl, self.trk, self.mads = [], [], [], []

    def warmup(self, gray: np.ndarray) -> None:
        """A frame before the chunk: only remembered as the predecessor."""
        small = downscale(crop(gray, self.region), self.scale)
        self.prev_small = small
        self.dup.is_duplicate(small)

    def feed(self, t: float, gray: np.ndarray) -> bool:
        """Process one frame; returns True if it carries new content (not a repeat)."""
        small = downscale(crop(gray, self.region), self.scale)
        if self.prev_small is not None and self.est.prev is None:
            self.est.step(self.prev_small)
        is_dup = self.dup.is_duplicate(small)
        self.ts.append(t)
        self.mads.append(self.dup.last_mad)
        st = None if is_dup else self.est.step(small)
        self.new.append(not is_dup)
        if st is None:
            self.ys.append(0.0); self.ps.append(0.0); self.rs.append(0.0); self.ok.append(True)
            self.inl.append(0); self.trk.append(0)
        else:
            self.ys.append(st.yaw); self.ps.append(st.pitch); self.rs.append(st.roll); self.ok.append(st.ok)
            self.inl.append(st.inliers); self.trk.append(st.tracked)
        self.prev_small = small
        return not is_dup

    def result(self) -> dict:
        return {
            "t": np.array(self.ts), "new": np.array(self.new, bool), "yaw": np.array(self.ys, np.float32),
            "pitch": np.array(self.ps, np.float32), "roll": np.array(self.rs, np.float32), "ok": np.array(self.ok, bool),
            "inliers": np.array(self.inl, np.int16), "tracked": np.array(self.trk, np.int16),
            "mad": np.array(self.mads, np.float32),
        }


def _run_chunk(job: _Job) -> dict:
    import cv2

    cv2.setNumThreads(1)
    proc = MotionProcessor(job.region, job.scale, job.cam, job.mask, job.params)
    for fr in iter_frames(job.video, start_s=max(0.0, job.start - MotionProcessor.WARMUP_S), threads=1):
        if fr.t >= job.end - 1e-6:
            break
        if fr.t < job.start - 1e-6:
            proc.warmup(fr.gray)
        else:
            proc.feed(fr.t, fr.gray)
    return {"start": job.start, **proc.result()}


def assemble_motion(parts: list[dict], info: dict) -> MotionResult:
    """Stitch per-chunk results (any order) into one aim track."""
    parts = sorted(parts, key=lambda d: d["start"])
    cat = lambda k: np.concatenate([d[k] for d in parts]) if parts else np.array([])  # noqa: E731
    res = MotionResult(
        t=cat("t"), new=cat("new"), yaw_step=cat("yaw"), pitch_step=cat("pitch"), roll_step=cat("roll"),
        ok=cat("ok"), inliers=cat("inliers"), tracked=cat("tracked"), mad=cat("mad"),
    )
    res.integrate()
    n_new = int(res.new.sum())
    res.info = {
        "version": MOTION_VERSION,
        "frames": int(len(res)),
        "new_frames": n_new,
        "duplicate_ratio": float(1 - n_new / max(1, len(res))),
        "ok_ratio": float(res.ok[res.new].mean()) if n_new else 0.0,
        "median_inliers": float(np.median(res.inliers[res.new & res.ok])) if n_new else 0.0,
        "median_quality": float(np.median(res.quality[res.new])) if n_new else 0.0,
        **info,
    }
    return res


# --------------------------------------------------------------------------- driver
def analyze_motion(
    rec: Recording,
    scale: float = 0.5,
    workers: Optional[int] = None,
    chunk_s: float = 30.0,
    progress: Callable[[float, str], None] = lambda f, m: None,
    params: Optional[MotionParams] = None,
    max_seconds: Optional[float] = None,
    spans: Optional[list[tuple[float, float]]] = None,
) -> MotionResult:
    """spans: analyse only these time ranges (firing windows); None = the whole video."""
    t0 = time.time()
    region = rec.main_rect
    cam = rec.camera().scaled(scale)
    progress(0.0, "HUD 영역 찾는 중…")
    mask, mask_info = static_mask(rec.video, region, scale, (cam.cx, cam.cy))

    duration = rec.duration_s or 0.0
    if max_seconds is not None:
        duration = min(duration, max_seconds) if duration else max_seconds
    if spans is not None:
        from ow_aim.analysis.windows import split_spans

        bounds = split_spans(spans, chunk_s)
    else:
        n_chunks = max(1, math.ceil(duration / chunk_s)) if duration else 1
        bounds = [(i * chunk_s, (i + 1) * chunk_s) for i in range(n_chunks)]
        if max_seconds is None:
            bounds[-1] = (bounds[-1][0], math.inf)
    p = asdict(params or MotionParams())
    jobs = [
        _Job(str(rec.video), s, e, (region.x, region.y, region.w, region.h), scale, (cam.focal_px, cam.cx, cam.cy), mask, p)
        for s, e in bounds
    ]
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 4) - 2, 12))
    parts: list[dict] = []
    progress(0.02, "시점 회전 계산 중…")
    if workers == 1 or len(jobs) == 1:
        for j in jobs:
            parts.append(_run_chunk(j))
            progress(0.02 + 0.96 * len(parts) / len(jobs), f"시점 회전 계산 중… {len(parts)}/{len(jobs)}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_chunk, j) for j in jobs]
            for f in as_completed(futs):
                parts.append(f.result())
                progress(0.02 + 0.96 * len(parts) / len(jobs), f"시점 회전 계산 중… {len(parts)}/{len(jobs)}")
    res = assemble_motion(parts, {
        "scale": scale,
        "mask": mask_info,
        "seconds": round(time.time() - t0, 1),
        "workers": workers,
        "spans": [list(x) for x in spans] if spans is not None else None,
        "covered_s": round(sum(b - a for a, b in spans), 3) if spans is not None else (rec.duration_s or None),
    })
    progress(1.0, "완료")
    return res


def motion_cache_path(rec: Recording) -> Path:
    return rec.analysis_dir / "motion.npz"


def get_motion(rec: Recording, force: bool = False, **kw) -> MotionResult:
    path = motion_cache_path(rec)
    if path.exists() and not force:
        try:
            m = MotionResult.load(path)
            want = kw.get("spans")
            if m.info.get("version") == MOTION_VERSION and m.info.get("spans") == ([list(x) for x in want] if want is not None else None):
                return m
        except Exception:
            pass
    m = analyze_motion(rec, **kw)
    m.save(path)
    return m
