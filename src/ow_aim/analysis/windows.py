"""Find when the player was shooting, so the expensive per-frame passes only look at those moments.

A coarse, cheap pass reads only the ammo counter (every 4th frame, no colour, no hitmarker) over
the whole video. Decoded with the same ammo rules as the full pass (stay / -1 per shot / refill),
every drop of the counter is a shot. Windows = each shot -1.5 s (the flick onto the target)
.. +0.5 s (hit confirmation, recovery). When the drop happened inside a stretch where the number
couldn't be read, the whole stretch is included.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ow_aim.analysis.hud import AmmoGeometry, HudJob, run_hud_chunk
from ow_aim.analysis.recording import Recording

Span = tuple[float, float]


@dataclass
class FiringWindows:
    spans: list[Span]
    info: dict = field(default_factory=dict)

    @property
    def covered_s(self) -> float:
        return float(sum(b - a for a, b in self.spans))


def merge_spans(spans: list[Span], gap: float = 0.5) -> list[Span]:
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(round(float(a), 4), round(float(b), 4)) for a, b in out]


def split_spans(spans: list[Span], chunk_s: float) -> list[Span]:
    """Cut long spans into pieces of at most chunk_s (parallel work units). Same input -> same pieces."""
    out: list[Span] = []
    for a, b in spans:
        n = max(1, int(np.ceil((b - a) / chunk_s)))
        step = (b - a) / n
        out += [(a + k * step, a + (k + 1) * step if k < n - 1 else b) for k in range(n)]
    return out


def windows_from_segments(
    segments: list[dict], max_ammo: int, duration: float, pre: float = 1.5, post: float = 0.5
) -> tuple[list[Span], int]:
    from ow_aim.analysis.events import decode_ammo, normalize_read, segment_weight

    obs = [normalize_read(s["value"], max_ammo) for s in segments]
    path = decode_ammo(obs, max_ammo, [segment_weight(s["n"]) for s in segments], times=[s["t"] for s in segments])
    t = [s["t"] for s in segments]
    spans: list[Span] = []
    shots = 0
    last_read = 0
    for k in range(1, len(segments)):
        if obs[k - 1] is not None:
            last_read = k - 1
        if path[k] < path[k - 1]:
            shots += int(path[k - 1] - path[k])
            # readable just before -> it changed right here; otherwise it changed somewhere in the
            # unreadable stretch since the last segment we could read
            earliest = t[k] if last_read == k - 1 else t[last_read + 1]
            spans.append((max(0.0, earliest - pre), min(duration, t[k] + post)))
    return merge_spans(spans), shots


def find_firing_windows(
    rec: Recording,
    geo: AmmoGeometry,
    max_ammo: int,
    pre: float = 1.5,
    post: float = 0.5,
    stride: int = 4,
    workers: Optional[int] = None,
    chunk_s: float = 30.0,
    progress: Callable[[float, str], None] = lambda f, m: None,
) -> FiringWindows:
    t0 = time.time()
    duration = rec.duration_s or 0.0
    n_chunks = max(1, math.ceil(duration / chunk_s)) if duration else 1
    bounds = [(i * chunk_s, (i + 1) * chunk_s if i < n_chunks - 1 else math.inf) for i in range(n_chunks)]
    m, a, cam = rec.main_rect, rec.ammo_rect, rec.camera()
    jobs = [
        HudJob(str(rec.video), s, e, (m.x, m.y, m.w, m.h), (a.x, a.y, a.w, a.h), geo, (cam.cx, cam.cy),
               stride=stride, hitmarker=False, min_read_frames=3 * stride)
        for s, e in bounds
    ]
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 4) - 2, 12))
    parts = []
    if workers == 1 or len(jobs) == 1:
        for j in jobs:
            parts.append(run_hud_chunk(j))
            progress(len(parts) / len(jobs), f"사격 구간 찾는 중… {len(parts)}/{len(jobs)}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for f in as_completed([ex.submit(run_hud_chunk, j) for j in jobs]):
                parts.append(f.result())
                progress(len(parts) / len(jobs), f"사격 구간 찾는 중… {len(parts)}/{len(jobs)}")
    parts.sort(key=lambda d: d["start"])
    segments = [s for p in parts for s in p["segments"]]
    spans, shots = windows_from_segments(segments, max_ammo, duration or (segments[-1]["t"] + 1 if segments else 0), pre, post)
    return FiringWindows(spans, {
        "method": "ammo_scan",
        "stride": stride,
        "segments": len(segments),
        "coarse_shots": shots,
        "windows": len(spans),
        "covered_s": round(sum(b - a for a, b in spans), 1),
        "duration_s": round(duration, 1),
        "seconds": round(time.time() - t0, 1),
        "pre_s": pre,
        "post_s": post,
    })
