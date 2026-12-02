"""Which shots hit: the hitmarker says *that* something was hit, the aim says *which* shot it was.

Why not just pair each hit 'X' with the shot right before it:
- The X is the server's confirmation. It shows up one network round trip after the shot (measured:
  ~0.07 s in a match, ~0.14 s in the practice range), which can be longer than the gap between two
  Soldier shots (~0.11 s). Pairing by time alone then hands every hit to the wrong shot.
- The X stays up ~0.3 s and the muzzle flash covers the crosshair for ~0.05 s after every shot. In
  a spray the X disappears behind each flash and "reappears" when it fades, which looks just like
  a new X. Inside a spray the X alone can't tell a hit from a miss next to it.

What the recording does show without any delay: where the crosshair was the moment the shot left
(the frame of the ammo drop). Overwatch favours the shooter, so what the player saw then decides
the hit (apart from weapon spread and barriers). So per spray we solve one small alignment problem:

- shots in order, each with a prior chance to hit from the aim (crosshair on an enemy or not),
- hitmarker onsets in order; an onset that appears out of nothing ("fresh") is a sure new hit,
  one on top of an X that was already up may be a new hit or just the old X reappearing,
- an onset belongs to a shot fired about one delay earlier; the delay is measured per recording
  (and follows slow ping changes), with a tolerance for its jitter,
- a shot can only be a hit if an X is up at some point after it (no X at all = certain miss).

The cheapest consistent assignment wins (dynamic programming, in time order).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

AimPrior = Callable[[float], float]  # shot time -> chance that it hit, judging by the aim alone


@dataclass
class JudgeParams:
    white_lo: float = 15.0  # X visible: white contrast at least this (same as the onset threshold)
    red_lo: float = 25.0  # ... or pink contrast at least this
    sigma: float = 0.03  # s, jitter of the delay shot -> X (ping wobble + where in the frame it lands)
    max_dev: float = 0.10  # s, an onset further than this from shot + delay can't be that shot's
    gate_after: float = 0.20  # s, after shot + delay an X must have been up for the shot to be a hit
    fresh_before: float = 0.15  # s of no X before an onset make it a sure new hit
    # a hit whose own X never showed as a separate onset: rare when its X is due in the clear
    # (-log 0.1), common when it is due while a later shot's muzzle flash covers the crosshair
    # (high ping: delay longer than the fire interval; practice range -log 0.6)
    hidden_cost: float = 2.3
    hidden_masked_cost: float = 0.5
    flash_s: float = 0.07  # how long a shot's muzzle flash covers the crosshair
    # high ping, X already up, its pop due in the clear (e.g. the last shot of a spray): the new X
    # only brightens the old one. Seen as a brightening by this factor -> as good as an onset.
    refresh_ratio: float = 1.08
    refresh_cost: float = 0.3
    spurious_cost: float = 3.0  # an onset on top of an existing X that is no new hit
    # an onset right after a shot's flash while an X was already up before that shot: may be the
    # old X showing again (it outlasts the flash) -> weaker proof. It goes to a shot only if the aim
    # doesn't say "beside every found enemy" (chance 0.18; the cut is at ~0.2, below "nothing
    # found" 0.24). That case also holds the shots into enemy barriers, which show the same white
    # X but don't count for the game. First match: 38.4 % vs the game's 38 %, flat for 1.3-1.5.
    reveal_cost: float = 1.4
    spurious_fresh_cost: float = 5.0  # an X out of nothing that belongs to no shot (rocket, ult)
    spray_gap: float = 0.6  # s between shots that splits sprays
    base_prior: float = 0.35  # chance to hit when nothing is known about the aim


def _nl(p: float) -> float:
    return -math.log(min(max(p, 1e-4), 1 - 1e-4))


class XTrace:
    """Hitmarker visibility over time, on frames with new content."""

    def __init__(self, t: np.ndarray, white: np.ndarray, pink: np.ndarray, p: JudgeParams,
                 kill: Optional[np.ndarray] = None):
        self.t = np.asarray(t, float)
        self.white = np.asarray(white, float)
        self.pink = np.asarray(pink, float)
        self.on = (self.white >= p.white_lo) | (self.pink >= p.red_lo)
        if kill is not None and len(kill) == len(self.t):
            self.on |= np.asarray(kill, float) >= 0.65  # the kill skull stands in for the X
        self.cum = np.concatenate([[0], np.cumsum(self.on)])
        self.level = np.maximum(self.white, self.pink)
        self.lo = p.white_lo

    def brightened(self, at: float, ratio: float) -> bool:
        """The X was up just before `at` and got brighter right after it (a new hit refreshed it)."""
        b = self.level[(self.t >= at - 0.05) & (self.t <= at - 0.01)]
        a = self.level[(self.t >= at + 0.01) & (self.t <= at + 0.06)]
        if not len(a) or not len(b):
            return False
        mb = float(np.median(b))
        return mb >= self.lo and float(np.median(a)) >= ratio * mb

    def frames_on(self, a: float, b: float) -> int:
        i, j = np.searchsorted(self.t, a), np.searchsorted(self.t, b, side="right")
        return int(self.cum[j] - self.cum[i])

    def pinkish(self, a: float, b: float) -> bool:
        i, j = np.searchsorted(self.t, a), np.searchsorted(self.t, b, side="right")
        if j <= i:
            return False
        sel = self.on[i:j]
        if not sel.any():
            return False
        return float(np.median(self.pink[i:j][sel])) >= 0.5 * float(np.median(self.white[i:j][sel])) + 10


def lone_residuals(hit_t: list[float], shot_t: np.ndarray, max_lag: float) -> list[tuple[float, float]]:
    """(time, delay) of hits with exactly one shot that could have caused them."""
    out = []
    for h in hit_t:
        near = shot_t[(shot_t >= h - max_lag) & (shot_t <= h + 0.03)]
        if len(near) == 1 and h - near[0] > 0.005:
            out.append((float(h), float(h - near[0])))
    return out


def lag_track(samples: list[tuple[float, float]], fallback: float, radius: float = 60.0, need: int = 6) -> Callable[[float], float]:
    """Delay at time t: median of the measured delays within +-radius s (ping changes slowly)."""
    if not samples:
        return lambda t: fallback
    ts = np.array([s[0] for s in samples])
    ls = np.array([s[1] for s in samples])
    order = np.argsort(ts)
    ts, ls = ts[order], ls[order]

    def at(t: float) -> float:
        lo, hi = np.searchsorted(ts, t - radius), np.searchsorted(ts, t + radius)
        if hi - lo >= need:
            return float(np.median(ls[lo:hi]))
        return fallback

    return at


def _sprays(times: list[float], gap: float) -> list[list[int]]:
    out: list[list[int]] = []
    for i, t in enumerate(times):
        if out and t - times[out[-1][-1]] <= gap:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def _align(shot_t, prior, gate, cover, hidden, onset_t, spur, lag, p: JudgeParams):
    """Min-cost monotonic assignment for one spray. Returns (per-shot onset index / -1 hidden / None miss)."""
    n, m = len(shot_t), len(onset_t)
    INF = float("inf")
    cost = np.full((n + 1, m + 1), INF)
    back: dict[tuple[int, int], tuple[int, int, str]] = {}
    cost[0, 0] = 0.0
    for j in range(n + 1):
        for k in range(m + 1):
            c = cost[j, k]
            if c == INF:
                continue
            if j < n:
                pr = prior[j] if gate[j] else 1e-3
                # miss
                v = c + _nl(1 - pr)
                if v < cost[j + 1, k]:
                    cost[j + 1, k], back[(j + 1, k)] = v, (j, k, "miss")
                # hit whose own X never showed separately (hidden under the flash / an X already up)
                if gate[j] and cover[j]:
                    v = c + _nl(pr) + hidden[j]
                    if v < cost[j + 1, k]:
                        cost[j + 1, k], back[(j + 1, k)] = v, (j, k, "hidden")
            if k < m:
                # onset that is no new hit of this spray
                v = c + spur[k]
                if v < cost[j, k + 1]:
                    cost[j, k + 1], back[(j, k + 1)] = v, (j, k, "spur")
            if j < n and k < m and gate[j]:
                dev = onset_t[k] - shot_t[j] - lag[j]
                if onset_t[k] - shot_t[j] > 0.005 and abs(dev) <= p.max_dev:
                    v = c + _nl(prior[j]) + 0.5 * (dev / p.sigma) ** 2
                    if v < cost[j + 1, k + 1]:
                        cost[j + 1, k + 1], back[(j + 1, k + 1)] = v, (j, k, "pair")
    res: list[Optional[int]] = [None] * n
    j, k = n, m
    while (j, k) != (0, 0):
        pj, pk, what = back[(j, k)]
        if what == "pair":
            res[pj] = pk
        elif what == "hidden":
            res[pj] = -1
        j, k = pj, pk
    return res


def judge_hits(
    shots: list[dict],
    hits: list[dict],
    x: XTrace,
    lag0: float,
    aim: Optional[AimPrior] = None,
    params: Optional[JudgeParams] = None,
) -> dict:
    """Sets hit / headshot / hit_t / hit_how on every shot and `shot` on every hitmarker onset.

    hit_how: "x" (its own X was seen), "hidden" (a hit inside a spray whose X was covered; decided
    with the aim), None for misses. Returns info (delay used, counts).
    """
    p = params or JudgeParams()
    for s in shots:
        s.update(hit=False, headshot=False, hit_t=None, hit_how=None, kill=False)
    for h in hits:
        h["shot"] = None
        h["fresh"] = bool(h.get("kill")) or x.frames_on(h["t"] - p.fresh_before, h["t"] - 0.012) == 0
    if not shots:
        return {"lag": None}
    shot_t = np.array([s["t"] for s in shots])
    for h in hits:
        h["reveal"] = False
        if h["fresh"]:
            continue
        for st in shot_t[(shot_t >= h["t"] - p.flash_s - 0.05) & (shot_t <= h["t"] - 0.02)]:
            if x.frames_on(st - 0.06, st - 0.005) >= 2:
                h["reveal"] = True
                break
    pri = [float(aim(t)) if aim is not None else p.base_prior for t in shot_t]
    lag_at: Callable[[float], float] = lambda t: lag0  # noqa: E731
    onset_t = np.array([h["t"] for h in hits])
    for it in range(2):  # 2nd round: delay re-measured from the first round's pairs (slow ping changes)
        assign: dict[int, Optional[int]] = {}
        for sp in _sprays(list(shot_t), p.spray_gap):
            a, b = shot_t[sp[0]], shot_t[sp[-1]]
            lags = [lag_at(float(shot_t[i])) for i in sp]
            lo = a + 0.005
            hi = b + max(lags) + p.max_dev
            ks = [k for k in range(len(hits)) if lo <= onset_t[k] <= hi]
            gate = [x.frames_on(shot_t[i] + 0.01, shot_t[i] + lags[n] + p.gate_after) >= 2 for n, i in enumerate(sp)]
            cover = [x.frames_on(shot_t[i] + lags[n] - 0.04, shot_t[i] + lags[n] + 0.12) >= 2 for n, i in enumerate(sp)]
            st = shot_t[sp]
            hidden = []
            for n, i in enumerate(sp):
                due = shot_t[i] + lags[n]  # when its X would show
                if np.any((st > shot_t[i]) & (st <= due) & (due <= st + p.flash_s)):
                    hidden.append(p.hidden_masked_cost)  # under a later shot's flash
                elif lags[n] - 0.05 >= p.flash_s and x.brightened(due, p.refresh_ratio):
                    hidden.append(p.refresh_cost)
                else:
                    hidden.append(p.hidden_cost)
            res = _align([shot_t[i] for i in sp], [pri[i] for i in sp], gate, cover, hidden,
                         [onset_t[k] for k in ks],
                         [p.spurious_fresh_cost if hits[k]["fresh"] else (p.reveal_cost if hits[k]["reveal"] else p.spurious_cost)
                          for k in ks], lags, p)
            for n, i in enumerate(sp):
                r = res[n]
                assign[i] = None if r is None else (-1 if r == -1 else ks[r])
        if it == 0:
            samples = [(float(onset_t[k]), float(onset_t[k] - shot_t[i])) for i, k in assign.items()
                       if k is not None and k >= 0 and hits[k]["fresh"]]
            if len(samples) < 6:
                break
            lag_at = lag_track(samples, lag0)
    taken: set[int] = set()
    for i, k in assign.items():
        s = shots[i]
        if k is None:
            continue
        if k >= 0 and k not in taken:
            taken.add(k)
            s.update(hit=True, headshot=bool(hits[k]["headshot"]), hit_t=float(onset_t[k]), hit_how="x",
                     kill=bool(hits[k].get("kill")))
            hits[k]["shot"] = i
        else:
            L = lag_at(s["t"])
            s.update(hit=True, headshot=x.pinkish(s["t"] + L - 0.02, s["t"] + L + 0.10), hit_t=float(s["t"] + L),
                     hit_how="hidden")
    return {
        "lag": lag0,
        "lag_range": [round(min(lag_at(t) for t in shot_t), 4), round(max(lag_at(t) for t in shot_t), 4)],
        "hits_seen": sum(1 for s in shots if s["hit_how"] == "x"),
        "hits_hidden": sum(1 for s in shots if s["hit_how"] == "hidden"),
        "aim_used": aim is not None,
    }


# --------------------------------------------------------------------------- aim prior
def aim_prior(enemies, center: tuple[float, float], focal: float, on_deg: float = 0.15, far_deg: float = 1.5) -> AimPrior:
    """Chance to hit from where the crosshair was at the shot, using the found enemies.

    Crosshair on an enemy -> likely (spread and barriers still make some of these misses);
    clearly beside every found enemy -> unlikely; nothing found -> unknown (the finder misses some).
    """
    cx, cy = center
    ta = np.asarray(enemies.t, float) if enemies is not None and enemies.t else np.zeros(0)

    def deg(px: float) -> float:
        return math.degrees(math.atan(px / focal))

    def prior(t: float) -> float:
        if not len(ta):
            return 0.35
        i = int(np.searchsorted(ta, t))
        j = min([k for k in (i - 1, i) if 0 <= k < len(ta)], key=lambda k: abs(ta[k] - t))
        if abs(ta[j] - t) > 0.05:
            return 0.35  # no look at the screen near this shot
        dets = [d for d in enemies.det[j] if not d.get("marker_only") and d.get("conf", 1.0) >= 0.3]
        if not dets:
            return 0.24
        best = math.inf
        for d in dets:
            x, y, w, h = d["box"]
            dx = max(x - cx, 0.0, cx - (x + w))
            dy = max(y - cy, 0.0, cy - (y + h))
            best = min(best, deg(math.hypot(dx, dy)))
        # measured on a match (hit share by distance): on 0.69, <0.3 deg 0.43, <1 deg 0.33,
        # further 0.14-0.27 (the finder still misses enemies, so "far" is weak evidence)
        if best <= 0.001:
            return 0.68
        if best <= on_deg + 0.15:
            return 0.45
        if best <= far_deg - 0.5:
            return 0.33
        return 0.18

    return prior
