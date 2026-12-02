"""How well do the enemy boxes agree with the hitmarkers? (no human labels needed)

A white X means the shot hit a body, a red X means it hit a head. The X appears a little after
the shot, so the check uses the frame of the shot itself (the ammo drop), not the
frame of the X. Only shots whose time was seen directly (not estimated) and where the aim was
nearly still around the shot are used: then a frame of timing error moves the crosshair by a
fraction of a degree at most.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ow_aim.analysis.enemies import EnemyTrack
from ow_aim.analysis.events import Events
from ow_aim.analysis.pipeline import MotionResult


@dataclass
class Anchor:
    t: float  # shot time
    kind: str  # "body" (white X) or "head" (red X)
    speed: float  # aim speed around the shot, deg/s


def hit_anchors(events: Events, motion: MotionResult, max_speed: float = 60.0, around: float = 0.02) -> list[Anchor]:
    """Shots that hit, with a directly seen shot time, while the aim was nearly still."""
    t, vy, vp = motion.angular_velocity()
    speed = np.hypot(vy, vp)
    out = []
    for s in events.shots:
        if not s.get("hit") or s.get("estimated"):
            continue
        sel = (t >= s["t"] - around) & (t <= s["t"] + around)
        if not sel.any():
            continue
        sp = float(np.max(speed[sel]))
        if sp <= max_speed:
            out.append(Anchor(float(s["t"]), "head" if s.get("headshot") else "body", sp))
    return out


def _deg(px: float, focal: float) -> float:
    return math.degrees(math.atan(px / focal))


def anchor_check(
    anchors: list[Anchor],
    enemies: EnemyTrack,
    center: tuple[float, float],
    focal: float,
    min_conf: float = 0.3,
    margin_px: float = 4.0,
    head_deg: float = 1.0,
) -> dict:
    """Share of body hits with the crosshair inside a body box, and of head hits near a head."""
    cx, cy = center
    body_in, head_near, head_err = [], [], []
    for a in anchors:
        dets = [d for d in enemies.at(a.t) if not d.get("marker_only") and d.get("conf", 1.0) >= min_conf]
        inside = any(
            d["box"][0] - margin_px <= cx <= d["box"][0] + d["box"][2] + margin_px
            and d["box"][1] - margin_px <= cy <= d["box"][1] + d["box"][3] + margin_px
            for d in dets
        )
        if a.kind == "body":
            body_in.append(inside)
        else:
            if dets:
                dh = min(math.hypot(d["head"][0] - cx, d["head"][1] - cy) for d in dets)
                err = _deg(dh, focal)
                head_err.append(err)
                head_near.append(err <= head_deg)
            else:
                head_near.append(False)
    return {
        "body_anchors": len(body_in),
        "body_inside": float(np.mean(body_in)) if body_in else None,
        "head_anchors": len(head_near),
        "head_near": float(np.mean(head_near)) if head_near else None,
        "head_error_median_deg": float(np.median(head_err)) if head_err else None,
    }


def check_recording(video, enemies: Optional[EnemyTrack] = None) -> dict:
    """Agreement numbers for an analysed recording (uses the cached analysis)."""
    from ow_aim.analysis.run import analyze

    a = analyze(video, clips=False)
    en = enemies if enemies is not None else a.enemies
    cam = a.rec.camera()
    anchors = hit_anchors(a.events, a.motion)
    return anchor_check(anchors, en, (cam.cx, cam.cy), cam.focal_px) | {"detector": en.info.get("detector", "outline")}


if __name__ == "__main__":
    import json
    import sys

    for v in sys.argv[1:]:
        print(v, json.dumps(check_recording(v), ensure_ascii=False))
