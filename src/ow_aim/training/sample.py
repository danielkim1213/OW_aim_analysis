"""Pick training frames from an analysed recording and propose boxes for them.

Which frames:
  hit   – shots that hit while the aim was nearly still: the shot frame (not the later X) has an
          enemy body (white X) or head (red X) right at the crosshair. These come first in review.
  fire  – evenly through the shooting windows.
  idle  – a few frames while not shooting (objective icons, payload, allies: things that are
          NOT enemies are just as important to learn).

Proposed boxes come from the trained model when there is one, otherwise from the red-outline
method; the user then only corrects them.
"""

from __future__ import annotations

import math
import zlib
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ow_aim.analysis.enemies import DetectParams, OutlineColor, detect, red_static_mask
from ow_aim.analysis.enemy_check import hit_anchors
from ow_aim.analysis.video import iter_frames
from ow_aim.training.dataset import Box, Dataset, Item, item_id

Progress = Callable[[float, str], None]


def head_box_from_point(hx: float, hy: float, body_w: float, body_h: float) -> list[float]:
    s = max(6.0, min(0.3 * body_w, 0.2 * body_h))
    return [hx - s / 2, hy - s / 2, s, s]


def outline_drafts(bgr, static) -> list[Box]:
    out = []
    for d in detect(bgr, OutlineColor(), DetectParams(), static):
        if d.get("marker_only") or d.get("conf", 0) < 0.7:
            continue
        x, y, w, h = d["box"]
        out.append(Box("body", [x, y, w, h], "draft", round(float(d["conf"]), 2)))
        out.append(Box("head", head_box_from_point(*d["head"], w, h), "draft", round(float(d["conf"]), 2)))
    return out


def _covers(boxes: list[Box], x: float, y: float, cls: str, pad: float = 4.0) -> bool:
    return any(b.cls == cls and b.box[0] - pad <= x <= b.box[0] + b.box[2] + pad
               and b.box[1] - pad <= y <= b.box[1] + b.box[3] + pad for b in boxes)


def _jitter(s: str) -> float:
    return (zlib.crc32(s.encode()) % 1000) / 2000.0  # 0..0.5: mixes recordings in the review order


def choose_times(
    shots_anchor: list[tuple[float, str]],
    spans: list[tuple[float, float]],
    duration: float,
    hit_gap: float = 0.5,
    fire_every: float = 1.0,
    idle_every: float = 4.0,
    max_hit: int = 200,
    max_fire: int = 250,
    max_idle: int = 60,
) -> list[tuple[float, str]]:
    """(time, kind) of the frames to keep, at least `hit_gap` apart for hit frames."""
    chosen: list[tuple[float, str]] = []
    # head hits first: rarer and the most useful
    for t, kind in sorted(shots_anchor, key=lambda a: (a[1] != "head", a[0])):
        if len([c for c in chosen if c[1] == "hit"]) >= max_hit:
            break
        if all(abs(t - c[0]) >= hit_gap for c in chosen):
            chosen.append((t, "hit"))
    hit_times = np.array(sorted(c[0] for c in chosen))
    fire = []
    for a, b in spans:
        for t in np.arange(a + fire_every / 2, b, fire_every):
            if not len(hit_times) or np.min(np.abs(hit_times - t)) >= 0.3:
                fire.append((float(t), "fire"))
    if len(fire) > max_fire:
        keep = np.linspace(0, len(fire) - 1, max_fire).round().astype(int)
        fire = [fire[i] for i in sorted(set(keep))]
    idle = []
    for t in np.arange(1.0, max(1.0, duration - 1.0), idle_every):
        if all(not (a - 0.5 <= t <= b + 0.5) for a, b in spans):
            idle.append((float(t), "idle"))
    if len(idle) > max_idle:
        keep = np.linspace(0, len(idle) - 1, max_idle).round().astype(int)
        idle = [idle[i] for i in sorted(set(keep))]
    return sorted(chosen + fire + idle)


def sample_recording(video: Path | str, ds: Optional[Dataset] = None, progress: Progress = lambda f, m: None,
                     drafter=None, **kw) -> int:
    """Add frames of one recording to the dataset; returns how many were added."""
    from ow_aim.analysis.run import analyze

    ds = ds or Dataset()
    progress(0.0, "녹화 분석 결과 불러오는 중…")
    a = analyze(video, progress=lambda f, m: progress(0.3 * f, m), clips=False)
    rec = a.rec
    cam = rec.camera()
    cx, cy = cam.cx, cam.cy
    anchors = hit_anchors(a.events, a.motion)
    shot_kind = {round(an.t, 4): an.kind for an in anchors}
    spans = list(a.windows.spans) if a.windows is not None else []
    duration = rec.duration_s or float(a.motion.t[-1])
    plan = [p for p in choose_times([(an.t, an.kind) for an in anchors], spans, duration, **kw)
            if not ds.has(item_id(rec.video, p[0]))]
    if not plan:
        progress(1.0, "새로 뽑을 장면이 없어요")
        return 0
    main = rec.main_rect
    static = None
    if drafter is None:
        progress(0.3, "화면에 붙은 빨간 표시 찾는 중…")
        static = red_static_mask(rec.video, main, OutlineColor(), DetectParams().scale)
    shots_t = np.array([s["t"] for s in a.events.shots]) if a.events.shots else np.zeros(0)
    added = 0
    k = 0
    progress(0.35, f"장면 뽑는 중… 0/{len(plan)}")
    for fr in iter_frames(rec.video):
        while k < len(plan) and plan[k][0] < fr.t - 0.05:
            k += 1  # frame missing in the file: skip that target
        if k >= len(plan):
            break
        t_target, kind = plan[k]
        if fr.t + 1e-6 < t_target:
            continue
        k += 1
        bgr = fr.region_bgr(main)
        boxes = drafter(bgr) if drafter is not None else outline_drafts(bgr, static)
        anchors_here = []
        if kind == "hit":
            j = np.flatnonzero(np.abs(shots_t - fr.t) < 0.003)
            for i in j:
                kd = shot_kind.get(round(float(shots_t[i]), 4))
                if kd:
                    anchors_here.append({"kind": kd, "x": cx, "y": cy})
        missed = any(not _covers(boxes, an["x"], an["y"], "body" if an["kind"] == "body" else "head",
                                 pad=4.0 if an["kind"] == "body" else 10.0) for an in anchors_here)
        base = {"hit": 2.0, "fire": 1.0, "idle": 1.1}[kind] + (1.0 if missed else 0.0) + (0.3 if boxes and kind == "fire" else 0.0)
        iid = item_id(rec.video, fr.t)
        item = Item(
            id=iid, video=str(rec.video), t=round(float(fr.t), 4), width=int(bgr.shape[1]), height=int(bgr.shape[0]),
            kind=kind, boxes=list(boxes), draft=list(boxes), anchors=anchors_here,
            priority=round(base + _jitter(iid), 4), focal=float(cam.focal_px),
        )
        ds.add(item, bgr)
        added += 1
        if added % 10 == 0:
            progress(0.35 + 0.65 * added / len(plan), f"장면 뽑는 중… {added}/{len(plan)}")
    progress(1.0, f"{added}장 추가했어요")
    return added


if __name__ == "__main__":
    import sys

    for v in sys.argv[1:]:
        n = sample_recording(v, progress=lambda f, m: print(f"{f * 100:5.1f}% {m}", flush=True))
        print(v, n)
