"""One decode, three analyses: view rotation, HUD (ammo + hitmarker) and enemies per frame.

The separate passes each decoded the same firing windows again; here every frame is decoded once
and handed to the three per-frame processors in turn. Results are identical to the separate
passes (same processors, same chunk boundaries) and are cached in the same files.

With a trained enemy model on the graphics card, the worker processes also hand the frames the
model needs (one per 1/30 s) to this process through a bounded queue, and the model runs on them
while the workers keep decoding. Before, a second pass decoded the whole recording again just for
the model (8-minute match: ~100 s extra). Same frames, same model -> same enemies.
"""

from __future__ import annotations

import multiprocessing
import os
import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Callable, Optional

import numpy as np

from ow_aim.analysis.enemies import (
    ENEMIES_VERSION,
    MODEL_EVERY,
    DetectParams,
    EnemyProcessor,
    EnemyTrack,
    OutlineColor,
    assemble_enemies,
    current_detector,
    first_per_cell,
    model_cell,
    red_static_mask,
)
from ow_aim.analysis.events import HudSignals, assemble_hud, hud_job
from ow_aim.analysis.hud import HUD_VERSION, AmmoGeometry, HudJob, HudProcessor
from ow_aim.analysis.motion import MotionParams
from ow_aim.analysis.pipeline import MotionProcessor, MotionResult, assemble_motion
from ow_aim.analysis.preprocess import static_mask
from ow_aim.analysis.recording import Recording
from ow_aim.analysis.video import iter_frames
from ow_aim.analysis.windows import split_spans
from ow_aim.core.layout import Rect

Spans = list[tuple[float, float]]


@dataclass
class CombinedJob:
    video: str
    start: float
    end: float
    main: tuple[int, int, int, int]
    # view rotation
    motion_scale: float
    motion_cam: tuple[float, float, float]
    motion_mask: Optional[np.ndarray]
    motion_params: dict
    # HUD (ammo counter + hitmarker)
    hud: HudJob
    # enemies
    color: OutlineColor
    enemy_params: DetectParams
    enemy_static: Optional[np.ndarray]
    enemies_inline: bool = True  # outline method: here; trained model: its own pass afterwards
    model_every: float = 0.0  # > 0: send the model's frames to the main process (graphics card there)


_MODEL_FRAMES = None  # queue to the main process (set in each worker process)


def _set_model_queue(q) -> None:
    global _MODEL_FRAMES
    _MODEL_FRAMES = q


def run_combined_chunk(job: CombinedJob) -> dict:
    import cv2

    cv2.setNumThreads(1)
    main = Rect(*job.main)
    motion = MotionProcessor(job.main, job.motion_scale, job.motion_cam, job.motion_mask, job.motion_params)
    hud = HudProcessor(job.hud)
    enemies = EnemyProcessor(job.color, job.enemy_params, job.enemy_static)
    sent, prev_cell = 0, None
    for fr in iter_frames(job.video, start_s=max(0.0, job.start - MotionProcessor.WARMUP_S), threads=1):
        if fr.t >= job.end - 1e-6:
            break
        if fr.t < job.start - 1e-6:
            motion.warmup(fr.gray)
            continue
        is_new = motion.feed(fr.t, fr.gray)
        hud.feed(fr.t, fr.gray, fr.region_bgr(hud.window_rect) if job.hud.hitmarker else None)
        if is_new and job.enemies_inline:  # repeated frames carry no new enemy information
            enemies.feed(fr.t, fr.region_bgr(main))
        if is_new and job.model_every and _MODEL_FRAMES is not None:
            c = model_cell(fr.t, job.model_every)  # the first new frame of each 1/30-s slot
            if c != prev_cell:
                prev_cell = c
                _MODEL_FRAMES.put((float(fr.t), fr.region_bgr(main)))
                sent += 1
    return {"start": job.start, "motion": motion.result(), "hud": hud.result(), "enemies": enemies.result(),
            "model_frames": sent}


class _GpuConsumer:
    """Runs the enemy model on the frames the workers send, while they keep decoding."""

    def __init__(self, q, batch: int = 16):
        from ow_aim.analysis.enemy_model import TorchEnemyModel

        self.model = TorchEnemyModel()
        self.q, self.batch = q, batch
        self.t: list[float] = []
        self.det: list = []
        self.received = 0
        self.expected: Optional[int] = None  # known once every worker has finished
        self.error: Optional[BaseException] = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _flush(self, buf: list) -> None:
        if buf:
            dets = self.model.detect_batch([f for _, f in buf])
            self.t.extend(t for t, _ in buf)
            self.det.extend(dets)
            buf.clear()

    def _run(self) -> None:
        buf: list = []
        try:
            while self.expected is None or self.received < self.expected:
                try:
                    item = self.q.get(timeout=0.2)
                except queue.Empty:
                    self._flush(buf)  # workers are slow right now: don't sit on a half batch
                    continue
                buf.append(item)
                self.received += 1
                if len(buf) >= self.batch:
                    self._flush(buf)
            self._flush(buf)
        except BaseException as e:  # noqa: BLE001 - reported to the caller, which falls back
            self.error = e
            while True:  # keep the queue drained so no worker blocks on a full queue
                try:
                    self.q.get(timeout=0.5)
                except queue.Empty:
                    if self.expected is not None:
                        break

    def finish(self, expected: int) -> tuple[list[float], list]:
        self.expected = expected
        self.thread.join()
        if self.error is not None:
            raise self.error
        return first_per_cell(self.t, self.det)


def analyze_combined(
    rec: Recording,
    spans: Spans,
    geo: Optional[AmmoGeometry],
    scale: float = 0.5,
    workers: Optional[int] = None,
    chunk_s: float = 30.0,
    progress: Callable[[float, str], None] = lambda f, m: None,
    motion_params: Optional[MotionParams] = None,
    color: Optional[OutlineColor] = None,
    enemy_params: Optional[DetectParams] = None,
) -> tuple[MotionResult, HudSignals, EnemyTrack]:
    t0 = time.time()
    region = rec.main_rect
    cam = rec.camera().scaled(scale)
    color = color or OutlineColor()
    enemy_params = enemy_params or DetectParams()
    progress(0.0, "화면에 고정된 부분 찾는 중…")
    mask, mask_info = static_mask(rec.video, region, scale, (cam.cx, cam.cy))
    model, detector = current_detector()
    red_static = None if model else red_static_mask(rec.video, region, color, enemy_params.scale)
    gpu = None
    if model:
        from ow_aim.analysis.enemy_model import gpu_ready

        if gpu_ready():
            frames_q = multiprocessing.get_context("spawn").Queue(maxsize=256)  # ~0.5 GB at most in flight
            try:
                gpu = _GpuConsumer(frames_q)
            except Exception:  # noqa: BLE001 - no card after all: the separate pass below handles it
                gpu = None
    mp = asdict(motion_params or MotionParams())
    pieces = split_spans(spans, chunk_s)
    jobs = [
        CombinedJob(
            str(rec.video), s, e, (region.x, region.y, region.w, region.h),
            scale, (cam.focal_px, cam.cx, cam.cy), mask, mp,
            hud_job(rec, geo, s, e),
            color, enemy_params, red_static, model is None, MODEL_EVERY if gpu is not None else 0.0,
        )
        for s, e in pieces
    ]
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 4) - 2, 12))
    parts: list[dict] = []
    msg = "시점·사격·적 분석 중…"
    progress(0.05, msg)
    if workers == 1 or len(jobs) <= 1:
        _set_model_queue(gpu.q if gpu is not None else None)
        try:
            for j in jobs:
                parts.append(run_combined_chunk(j))
                progress(0.05 + 0.95 * len(parts) / max(1, len(jobs)), f"{msg} {len(parts)}/{len(jobs)}")
        finally:
            _set_model_queue(None)
    else:
        pool_kw = {"mp_context": multiprocessing.get_context("spawn"), "initializer": _set_model_queue,
                   "initargs": (gpu.q,)} if gpu is not None else {}
        with ProcessPoolExecutor(max_workers=workers, **pool_kw) as ex:
            for f in as_completed([ex.submit(run_combined_chunk, j) for j in jobs]):
                parts.append(f.result())
                progress(0.05 + 0.95 * len(parts) / len(jobs), f"{msg} {len(parts)}/{len(jobs)}")
    seconds = round(time.time() - t0, 1)
    span_key = [list(x) for x in spans]
    common = {"seconds": seconds, "workers": workers, "spans": span_key, "combined": True}
    motion = assemble_motion([{"start": p["start"], **p["motion"]} for p in parts], {
        "scale": scale, "mask": mask_info, "covered_s": round(sum(b - a for a, b in spans), 3), **common,
    })
    sig = assemble_hud([{"start": p["start"], **p["hud"]} for p in parts], {
        "hud_version": HUD_VERSION, "geometry": geo.to_dict() if geo else None, **common,
    })
    if model is None:
        enemies = assemble_enemies([{"start": p["start"], **p["enemies"]} for p in parts], {
            "static_masked": None if red_static is None else float(np.mean(red_static == 0)), "detector": detector, **common,
        })
    else:
        from ow_aim.analysis.enemies import detect_enemies

        enemies = None
        if gpu is not None:
            try:
                t, det = gpu.finish(sum(p.get("model_frames", 0) for p in parts))
                enemies = EnemyTrack(t, det, {
                    "version": ENEMIES_VERSION, "frames": len(t), "frames_with_enemy": sum(1 for d in det if d),
                    "seconds": round(time.time() - t0, 1), "detector": detector, "device": "gpu", "one_read": True,
                })
            except Exception:  # noqa: BLE001 - the model failed mid-way: run it again on its own
                enemies = None
        if enemies is None:
            enemies = detect_enemies(rec, motion.t[motion.new], spans=spans, progress=progress)
        enemies.info["spans"] = span_key
    return motion, sig, enemies
