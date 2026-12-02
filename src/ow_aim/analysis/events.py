"""Stage C+D: shots (ammo counter) and hits/headshots (hitmarker) as timed events.

1. One parallel pass collects HUD signals per frame (hud.py).
2. Ammo values per segment are decoded with Viterbi: between two shown numbers the count can only
   stay, drop by one (a shot) or jump to full (reload). This repairs OCR misreads and unread frames.
3. Hitmarker onsets (sudden jumps of the diagonal-X contrast) are found; hitjudge.py decides which
   shots hit from them and from where the crosshair was at each shot.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ow_aim.analysis.hitjudge import AimPrior, JudgeParams, XTrace, judge_hits
from ow_aim.analysis.hud import HUD_VERSION, AmmoGeometry, DigitReader, HudJob, locate_ammo_geometry, run_hud_chunk, shifted, sub, white_strokes
from ow_aim.analysis.recording import Recording
from ow_aim.analysis.video import crop, iter_frames
from ow_aim.core.layout import focal_length_px

EVENTS_VERSION = 15


# --------------------------------------------------------------------------- ammo decoding
def decode_ammo(
    obs: list[Optional[int]],
    max_ammo: int,
    weights: Optional[list[float]] = None,
    p_stay: float = 0.55,
    p_shot: float = 0.40,
    p_reload: float = 0.045,
    p_correct: float = 0.9,
    eps: float = 1e-12,
    times: Optional[list[float]] = None,
    shot_interval: float = 0.05,  # upper bound on fire rate (20/s): leaves room for fire-rate buffs
    p_more: float = 0.5,
) -> np.ndarray:
    """Most likely true ammo value per segment given noisy OCR reads (None = unread).

    `eps` is the weight of any other change (e.g. 22 -> 2): tuned on a real match so the digit
    animation during reloads can't fake a chain of shots (impossible <70 ms shot gaps 107 -> 18).

    With `times` (segment start times), a drop of several shots between two segments is allowed
    when the earlier segment lasted long enough to fire them (one shot per `shot_interval`), e.g.
    30 -> [4 s unreadable] -> 25 = five shots. Without it, such drops looked like a misread and the
    shots were lost.
    """
    S = max_ammo + 1

    def build(max_drop: int) -> np.ndarray:
        # Not normalised per row on purpose: an empty magazine can't drop any further, and
        # normalising handed its shot share to "stay", making 0 almost free to stay at. With the
        # muzzle flash splitting a reload into dozens of unreadable bits, the decoder then ran the
        # count down to 0 before the reload (19 -> 0 in 0.2 s: 19 fake shots, shown as misses).
        # Staying now costs the same at every count.
        T = np.full((S, S), eps)
        for v in range(S):
            T[v, v] = p_stay
            for d in range(1, min(v, max_drop) + 1):
                T[v, v - d] = p_shot * p_more ** (d - 1)
            if v < max_ammo:
                T[v, max_ammo] += p_reload
        return np.log(T)

    cache: dict[int, np.ndarray] = {}

    def logT_for(k: int) -> np.ndarray:
        md = 1
        if times is not None:
            md = max(1, min(max_ammo, 1 + int((times[k] - times[k - 1]) / shot_interval)))
        if md not in cache:
            cache[md] = build(md)
        return cache[md]

    wrong = math.log((1 - p_correct) / max_ammo)
    right = math.log(p_correct)

    def emis(k):
        o = obs[k]
        e = np.zeros(S)
        if o is not None and 0 <= o <= max_ammo:
            e[:] = wrong
            e[o] = right
            if weights is not None:
                e *= weights[k]  # a number shown for many frames is stronger evidence than a flicker
        return e

    n = len(obs)
    if n == 0:
        return np.zeros(0, int)
    score = emis(0) - math.log(S)
    back = np.zeros((n, S), np.int32)
    for k in range(1, n):
        cand = score[:, None] + logT_for(k)  # from -> to
        back[k] = np.argmax(cand, axis=0)
        score = cand[back[k], np.arange(S)] + emis(k)
    path = np.zeros(n, int)
    path[-1] = int(np.argmax(score))
    for k in range(n - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    return path


# --------------------------------------------------------------------------- results
@dataclass
class HudSignals:
    t: np.ndarray
    hm_white: np.ndarray
    hm_red: np.ndarray
    hud_level: np.ndarray
    segments: list[dict]
    info: dict = field(default_factory=dict)
    hud_sway: Optional[np.ndarray] = None  # (n, 2) HUD offset in px (moves when the player moves / is hit)
    hm_kill: Optional[np.ndarray] = None  # share of the crosshair's surroundings covered by the kill skull


@dataclass
class Events:
    shots: list[dict]  # t, ammo_before, ammo_after, hit, headshot, hit_t
    reloads: list[dict]  # t, before, after
    hits: list[dict]  # hitmarker onsets: t, headshot, strength, shot (index or None)
    dead: list[tuple[float, float]]  # intervals with dimmed HUD
    ammo_track: dict  # t (segment starts), value
    info: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "version": EVENTS_VERSION,
            "shots": self.shots,
            "reloads": self.reloads,
            "hits": self.hits,
            "dead": [list(d) for d in self.dead],
            "ammo_track": self.ammo_track,
            "info": self.info,
        }

    @classmethod
    def from_json(cls, d: dict) -> "Events":
        return cls(d["shots"], d["reloads"], d["hits"], [tuple(x) for x in d["dead"]], d["ammo_track"], d["info"])


# --------------------------------------------------------------------------- signal pass
def collect_hud_signals(
    rec: Recording,
    workers: Optional[int] = None,
    chunk_s: float = 30.0,
    progress: Callable[[float, str], None] = lambda f, m: None,
    max_seconds: Optional[float] = None,
    spans: Optional[list[tuple[float, float]]] = None,
    geo: Optional[AmmoGeometry] = None,
) -> tuple[HudSignals, Optional[AmmoGeometry]]:
    t0 = time.time()
    ammo = rec.ammo_rect
    if geo is None:
        geo = locate_ammo_geometry(rec.video, ammo) if ammo is not None else None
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
    jobs = [hud_job(rec, geo, s, e) for s, e in bounds]
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 4) - 2, 12))
    parts = []
    progress(0.0, "탄창·히트마커 읽는 중…")
    if workers == 1 or len(jobs) == 1:
        for j in jobs:
            parts.append(run_hud_chunk(j))
            progress(len(parts) / len(jobs), f"탄창·히트마커 읽는 중… {len(parts)}/{len(jobs)}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for f in as_completed([ex.submit(run_hud_chunk, j) for j in jobs]):
                parts.append(f.result())
                progress(len(parts) / len(jobs), f"탄창·히트마커 읽는 중… {len(parts)}/{len(jobs)}")
    return assemble_hud(parts, {
        "hud_version": HUD_VERSION,
        "geometry": geo.to_dict() if geo else None, "seconds": round(time.time() - t0, 1), "workers": workers,
        "spans": [list(x) for x in spans] if spans is not None else None,
    }), geo


def hud_job(rec: Recording, geo: Optional[AmmoGeometry], start: float, end: float, **kw) -> HudJob:
    m, a, cam = rec.main_rect, rec.ammo_rect, rec.camera()
    return HudJob(
        str(rec.video), start, end, (m.x, m.y, m.w, m.h),
        (a.x, a.y, a.w, a.h) if a else None,
        geo,
        (cam.cx, cam.cy),
        probe_scale=rec.layout.focal_px / focal_length_px(1920, 1080),
        **kw,
    )


def assemble_hud(parts: list[dict], info: dict) -> HudSignals:
    parts = sorted(parts, key=lambda d: d["start"])
    cat = lambda k: np.concatenate([p[k] for p in parts]) if parts else np.array([])  # noqa: E731
    return HudSignals(
        t=cat("t"), hm_white=cat("hm_white"), hm_red=cat("hm_red"), hud_level=cat("hud_level"),
        segments=[s for p in parts for s in p["segments"]],
        info=info,
        hud_sway=np.concatenate([p["hud_sway"] for p in parts]) if parts else None,
        hm_kill=np.concatenate([p["hm_kill"] for p in parts]) if parts else None,
    )


def read_max_ammo(rec: Recording, geo: AmmoGeometry, samples: int = 12) -> Optional[int]:
    reader = DigitReader()
    vals = []
    for fr in iter_frames(rec.video, keyframes_only=True):
        ag = crop(fr.gray, rec.ammo_rect)
        dx, dy, score = geo.align(white_strokes(ag))
        r = shifted(geo.maximum, dx, dy, ag.shape)
        if score < 0.45 or r is None:
            continue
        v, _ = reader.read(sub(ag, r))
        if v is not None:
            vals.append(v)
        if len(vals) >= samples:
            break
    return Counter(vals).most_common(1)[0][0] if vals else None


def local_fire_interval(shot_times: list[float], fallback: float, radius: float = 1.5) -> Callable[[float], float]:
    """Seconds between shots around time t, measured from consecutive shots (gaps < 0.25 s).

    Uses the gaps within +-radius of t, else the whole recording, else `fallback`.
    """
    ts = np.sort(np.asarray(shot_times, dtype=np.float64))
    g = np.diff(ts)
    keep = (g > 0.03) & (g < 0.25)
    mids = (ts[:-1] + ts[1:])[keep] / 2
    gaps = g[keep]
    overall = float(np.median(gaps)) if len(gaps) >= 5 else fallback

    def at(t: float) -> float:
        if not len(gaps):
            return overall
        lo, hi = np.searchsorted(mids, t - radius), np.searchsorted(mids, t + radius)
        return float(np.median(gaps[lo:hi])) if hi - lo >= 3 else overall

    return at


def _pair_count(hit_t: np.ndarray, shot_t: np.ndarray, lag: float, tol: float) -> tuple[int, list[float]]:
    """One-to-one pairs (in time order) of hits with shots fired `lag` earlier (+-tol)."""
    used: set[int] = set()
    res: list[float] = []
    for h in hit_t:
        e = h - lag
        k = int(np.searchsorted(shot_t, e))
        best = None
        for j in (k - 2, k - 1, k, k + 1):
            if 0 <= j < len(shot_t) and j not in used and abs(shot_t[j] - e) <= tol:
                if best is None or abs(shot_t[j] - e) < abs(shot_t[best] - e):
                    best = j
        if best is not None:
            used.add(best)
            res.append(float(h - shot_t[best]))
    return len(res), res


def estimate_hit_lag(hit_t: np.ndarray, shot_t: np.ndarray, max_lag: float = 0.30, tol: float = 0.035,
                     step: float = 0.005, fallback: float = 0.06) -> float:
    """Delay from a shot to its hitmarker, from the recording itself.

    Tries every delay up to max_lag and keeps the one that pairs the most hitmarkers with shots.
    Inside a spray a delay one fire interval too short pairs just as well, but single taps and the
    last shot of a spray only fit the true delay. Ties go to the delay that fits shots with no
    other shot nearby (no confusion possible there).
    """
    hit_t = np.sort(np.asarray(hit_t, float))
    shot_t = np.sort(np.asarray(shot_t, float))
    if len(hit_t) == 0 or len(shot_t) == 0:
        return fallback
    lags = np.arange(0.0, max(step, max_lag) + 1e-9, step)
    counts = np.array([_pair_count(hit_t, shot_t, L, tol)[0] for L in lags])
    best = counts.max()
    if best == 0:
        return fallback
    # contiguous runs of delays that reach the best count
    runs: list[list[float]] = []
    for L, c in zip(lags, counts):
        if c == best:
            if runs and L - runs[-1][-1] <= step * 1.5:
                runs[-1].append(float(L))
            else:
                runs.append([float(L)])
    lone = []  # hits with exactly one shot in the plausible range before them
    for h in hit_t:
        near = shot_t[(shot_t >= h - max_lag) & (shot_t <= h + 0.03)]
        if len(near) == 1:
            lone.append(float(h - near[0]))
    if len(runs) > 1 and lone:
        ref = float(np.median(lone))
        run = min(runs, key=lambda r: abs(np.median(r) - ref))
    else:
        run = runs[-1] if len(runs) > 1 else runs[0]
    _, res = _pair_count(hit_t, shot_t, float(np.median(run)), tol)
    return float(np.median(res)) if res else float(np.median(run))


def _place_burst(segs: list[dict], lr: int, t_end: float, d: int, fire_at: Callable[[float], float],
                 snap: float = 0.03) -> list[float]:
    """Times of the d shots fired between the last readable number (segment lr) and the next one.

    The muzzle flash lights up the semi-transparent ammo counter, so the counter stops being
    readable the moment the first shot leaves: the first unreadable stretch starts with that shot.
    When the unreadable stretch is about as long as the burst, the shots are placed forward from
    its start at the measured fire interval (practice range: the old backward placement from the
    next readable number put single shots ~50 ms late). A much longer stretch (background changes
    before the shooting) keeps the backward placement. Each time snaps to the nearest moment the
    counter's look changed (the digit itself changes there).
    """
    first = float(segs[lr + 1]["t"]) if lr + 1 < len(segs) else t_end
    step = fire_at(t_end)
    if t_end - first <= (d - 1) * step + 0.08:
        ideal = [min(first + i * step, t_end) for i in range(d)]
    else:
        ideal = [max(first, t_end - (d - 1 - i) * step) for i in range(d)]
    bounds = np.array([float(s["t"]) for s in segs[lr + 1:] if first <= float(s["t"]) <= t_end + 1e-9])
    out: list[float] = []
    for t in ideal:
        if len(bounds):
            b = float(bounds[np.argmin(np.abs(bounds - t))])
            if abs(b - t) <= snap and (not out or b > out[-1] + 0.03):
                t = b
        if out and t <= out[-1]:
            t = out[-1] + 0.03
        out.append(t)
    return out


def segment_weight(n_frames: int) -> float:
    """How much an OCR read counts: 1-2 frame flickers barely, a settled number fully."""
    return 0.25 if n_frames <= 2 else (0.6 if n_frames <= 5 else 1.0)


def normalize_read(v: Optional[int], max_ammo: int) -> Optional[int]:
    """OCR sometimes includes the '|' separator as a trailing 1 ('301' -> 30)."""
    if v is None:
        return None
    if v > max_ammo and str(v).endswith("1") and len(str(v)) > 1:
        v = int(str(v)[:-1])
    return v if 0 <= v <= max_ammo else None


# --------------------------------------------------------------------------- event extraction
def _onsets(
    t: np.ndarray, x: np.ndarray, new: np.ndarray, lo: float, jump_abs: float, jump_rel: float,
    nms_s: "float | Callable[[float], float]" = 0.08,
    persist: int = 0, keep: float = 0.6, need: int = 2,
) -> list[int]:
    """Frames where a hitmarker (re)appears: the signal jumps relative to its recent level.

    A hitmarker lingers ~150 ms, so during continuous hits the next one appears on top of the
    fading previous one; the jump, not the level, marks a new hit. One marker can also flash twice
    while it appears, so jumps closer than `nms_s` are one hit (Soldier fires every ~0.11 s;
    35 ms let one marker count twice: 45.3% vs the game's 38% on the first match, 80 ms -> 43.7%).
    """
    idx = np.flatnonzero(new)
    xs = x[idx].astype(np.float64)
    cand = []
    for k in range(1, len(idx)):
        base = xs[max(0, k - 3):k].min()
        d = xs[k] - base
        if xs[k] >= lo and d >= max(jump_abs, jump_rel * xs[k]):
            cand.append((k, d))
    out: list[int] = []
    last_t = -1e9
    gap_at = nms_s if callable(nms_s) else (lambda _t: nms_s)
    for k, d in cand:
        ti = t[idx[k]]
        if ti - last_t < gap_at(float(ti)):
            continue
        if persist:
            # a real hitmarker stays up ~0.1-0.15 s; an enemy outline sweeping across the
            # diagonals (e.g. a dashing Genji) spikes for a single frame
            nxt = xs[k + 1 : k + 1 + persist]
            if int((nxt >= keep * xs[k]).sum()) < need:
                continue
        out.append(int(idx[k]))
        last_t = ti
    return out


def _kill_onsets(t: np.ndarray, kill: np.ndarray, new: np.ndarray, lo: float = 0.65, gap: float = 0.4) -> list[int]:
    """Frames where the elimination skull appears: most of the crosshair's surroundings turn pink
    and stay so (the skull lasts ~0.3 s; 3 of the next 4 new frames)."""
    idx = np.flatnonzero(new)
    k = kill[idx]
    out: list[int] = []
    last = -1e9
    for n in range(len(idx)):
        if k[n] < lo or (n > 0 and k[n - 1] >= lo):
            continue
        if int((k[n + 1 : n + 5] >= lo).sum()) < 3:
            continue
        if t[idx[n]] - last >= gap:
            out.append(int(idx[n]))
        last = t[idx[n]]
    return out


def extract_events(
    sig: HudSignals,
    new: np.ndarray,
    max_ammo: int,
    white_lo: float = 15.0,  # with the persistence check; practice range body magazine 27 -> 29 of 30, misses 0
    fire_interval: float = 0.11,  # fallback only (Soldier: 76); the real interval is measured per moment
    red_lo: float = 25.0,
    hit_window: tuple[float, float] = (-0.03, 0.30),  # [1] = longest shot -> X delay considered
    dead_level: float = 120.0,
    aim: Optional[AimPrior] = None,  # shot time -> chance it hit judging by the aim (enemies found)
) -> Events:
    t = sig.t
    # ---- ammo -> shots / reloads
    segs = sig.segments
    obs = [normalize_read(s["value"], max_ammo) for s in segs]
    weights = [segment_weight(s["n"]) for s in segs]
    path = decode_ammo(obs, max_ammo, weights, times=[s["t"] for s in segs])
    # A shot is an ammo drop - nothing else. Every drop between two numbers we could read belongs
    # to one burst: its size is (last read - next read), only its timing has to be estimated.
    shots, reloads, bursts = [], [], []
    last_read_k, cur = 0, None
    for k in range(1, len(segs)):
        if obs[k - 1] is not None:
            last_read_k = k - 1
        a, b = int(path[k - 1]), int(path[k])
        if b < a:
            if cur is not None and cur["lr"] == last_read_k:
                cur["k_last"], cur["d"] = k, cur["d"] + (a - b)
            else:
                cur = {"lr": last_read_k, "k_first": k, "k_last": k, "d": a - b, "a": a}
                bursts.append(cur)
        elif b > a:
            reloads.append({"t": float(segs[k]["t"]), "before": a, "after": b})
            cur = None  # a reload ends the burst

    def burst_end(g: dict) -> float:
        """When the burst's last shot is known to be done: the next readable number (or a reload)."""
        for k in range(g["k_last"], len(segs)):
            if obs[k] is not None or (k > g["k_last"] and path[k] > path[k - 1]):
                return float(segs[k]["t"])
        return float(segs[g["k_last"]]["t"])

    timed = [g for g in bursts if g["d"] == 1 and g["k_first"] == g["lr"] + 1]
    for g in timed:  # readable right before, one step down: the number changed right here
        shots.append({"t": float(segs[g["k_first"]]["t"]), "ammo_before": g["a"], "ammo_after": g["a"] - 1,
                      "estimated": False})
    # Fire rate from the video itself: gaps between shots whose time we saw. Fire-rate buffs
    # (e.g. Kiriko's ultimate) change it, so it's looked up per moment, not assumed.
    fire_at = local_fire_interval([s["t"] for s in shots], fire_interval)
    for g in bursts:
        if g in timed:
            continue
        for j, ts in enumerate(_place_burst(segs, g["lr"], burst_end(g), g["d"], fire_at)):
            shots.append({"t": ts, "ammo_before": g["a"] - j, "ammo_after": g["a"] - j - 1, "estimated": True})
    shots.sort(key=lambda s: s["t"])
    # no shots while the HUD is hidden/dimmed (death, respawn, killcam)
    if sig.hud_level.size:
        ref = float(np.median(sig.hud_level))
        def hud_ok(ts: float) -> bool:
            i = int(np.clip(np.searchsorted(t, ts), 0, len(t) - 1))
            return float(sig.hud_level[max(0, i - 2): i + 3].max()) >= 0.5 * ref
        shots = [s for s in shots if hud_ok(s["t"])]

    # ---- hitmarker onsets
    # must stay up like a real marker (2 of the next 3 new frames): lets the threshold drop from
    # 25 to 15 so the faint first X of a spray counts, without bright one-frame flashes counting
    # one hitmarker can flash twice; two real hits can't be closer than the fire interval
    shot_ts = [s["t"] for s in shots if not s.get("estimated")]
    fire_at = local_fire_interval(shot_ts, fire_interval)
    merge_at = lambda tt: float(np.clip(0.72 * fire_at(tt), 0.04, 0.09))  # noqa: E731  (0.08 s at Soldier's normal rate)
    on_w = _onsets(t, sig.hm_white, new, white_lo, 14.0, 0.3, nms_s=merge_at, persist=3)
    # The headshot X is pink-red: its arms raise the red contrast AND read as dark in the white
    # (min-channel) contrast. red - white makes it stand out on red-outlined targets and bright
    # backgrounds; a white (body) X drives it strongly negative. Practice range, 30 known headshots
    # per magazine: red alone found 21 and 20, red - white finds 25 and 26; body / miss / no-recoil
    # magazines stay exact (0 false headshots), match accuracy 39.0% vs the game's 38%.
    pink = (sig.hm_red - sig.hm_white).astype(np.float32)
    # must stay up for 2 of the next 3 new frames (match: a dashing Genji's outline gave a false
    # headshot; with this 63 -> 55 headshots, practice-range headshots 26 -> 25 of 30)
    on_r = _onsets(t, pink, new, red_lo, 15.0, 0.15, nms_s=merge_at, persist=3)
    # elimination skull: replaces (or joins) the X on the killing shot; it covers the crosshair
    kill = sig.hm_kill if sig.hm_kill is not None and len(sig.hm_kill) == len(t) else np.zeros(len(t), np.float32)
    on_k = _kill_onsets(t, kill, new)
    hits = []
    used = set()
    for i in sorted(set(on_w) | set(on_r)):
        if any(abs(i - u) <= 1 for u in used):
            continue
        used.add(i)
        nxt = slice(i, min(len(t), i + 4))
        head = float(pink[nxt].max()) >= red_lo and float(pink[nxt].max()) > float(sig.hm_white[nxt].max()) * 0.5
        hits.append({"t": float(t[i]), "headshot": bool(head), "white": float(sig.hm_white[i]), "red": float(sig.hm_red[i]),
                     "shot": None, "kill": False})
    for i in on_k:
        same = [h for h in hits if abs(h["t"] - float(t[i])) <= 0.04]
        if same:  # the skull came with an X: that X was the killing hit
            for h in same:
                h["kill"] = True
            continue
        # the skull hides most of the X; a headshot's pink arms still show faintly as it appears
        nxt = slice(max(0, i - 6), min(len(t), i + 6))
        head = float(pink[nxt].max()) >= 0.6 * red_lo and float(pink[nxt].max()) > float(sig.hm_white[nxt].max())
        hits.append({"t": float(t[i]), "headshot": bool(head), "white": float(sig.hm_white[i]),
                     "red": float(sig.hm_red[i]), "shot": None, "kill": True})
    hits.sort(key=lambda h: h["t"])

    # ---- which shots hit (see hitjudge.py: the X proves a hit, the aim at the shot says which one)
    shot_t = np.array([s["t"] for s in shots])
    typical = None
    judge_info: dict = {}
    if len(shot_t):
        seen = np.array([not s.get("estimated") for s in shots])
        typical = estimate_hit_lag(np.array([h["t"] for h in hits]), shot_t[seen], max_lag=hit_window[1])
        xt = XTrace(t[new], sig.hm_white[new], pink[new], JudgeParams(white_lo=white_lo, red_lo=red_lo), kill=kill[new])
        judge_info = judge_hits(shots, hits, xt, typical, aim=aim)
    else:
        for h in hits:
            h["shot"] = None

    # ---- dead intervals (HUD dimmed)
    dead = []
    if sig.hud_level.size and float(np.median(sig.hud_level)) > dead_level:
        dim = sig.hud_level < dead_level
        i = 0
        while i < len(dim):
            if dim[i]:
                j = i
                while j < len(dim) and dim[j]:
                    j += 1
                if t[min(j, len(t) - 1)] - t[i] > 1.0:
                    dead.append((float(t[i]), float(t[min(j, len(t) - 1)])))
                i = j
            else:
                i += 1

    n_read = sum(o is not None for o in obs)
    agree = sum(1 for o, p in zip(obs, path) if o is not None and o == p)
    return Events(
        shots=shots,
        reloads=reloads,
        hits=hits,
        dead=dead,
        ammo_track={"t": [float(s["t"]) for s in segs], "value": [int(v) for v in path]},
        info={
            "max_ammo": max_ammo,
            "segments": len(segs),
            "segments_read": n_read,
            "ocr_agreement": round(agree / max(1, n_read), 4),
            "typical_hit_lag_s": typical,
            "judge": judge_info,
        },
    )


# --------------------------------------------------------------------------- driver + cache
def events_cache_path(rec: Recording) -> Path:
    return rec.analysis_dir / "events.json"


def signals_cache_path(rec: Recording) -> Path:
    return rec.analysis_dir / "hud_signals.npz"


def save_signals(sig: HudSignals, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, t=sig.t, hm_white=sig.hm_white, hm_red=sig.hm_red, hud_level=sig.hud_level,
        hud_sway=sig.hud_sway if sig.hud_sway is not None else np.zeros((0, 2)),
        hm_kill=sig.hm_kill if sig.hm_kill is not None else np.zeros(0, np.float32),
        segments=np.array(json.dumps(sig.segments)), info=np.array(json.dumps(sig.info)),
    )


def load_signals(path: Path) -> HudSignals:
    z = np.load(path, allow_pickle=False)
    kill = z["hm_kill"] if "hm_kill" in z.files and len(z["hm_kill"]) == len(z["t"]) else None
    return HudSignals(z["t"], z["hm_white"], z["hm_red"], z["hud_level"], json.loads(str(z["segments"])),
                      json.loads(str(z["info"])), z["hud_sway"] if "hud_sway" in z.files else None, kill)


def signals_current(sig: HudSignals) -> bool:
    """Made by the current HUD pass (older ones lack the newer measurements)."""
    return sig.info.get("hud_version", 1) == HUD_VERSION
