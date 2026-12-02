"""Which shots hit: hitmarker + aim at the shot, robust to the hitmarker's network delay."""

import numpy as np
import pytest

from ow_aim.analysis.events import _place_burst, local_fire_interval
from ow_aim.analysis.hitjudge import JudgeParams, XTrace, judge_hits, lag_track

FPS = 240
STEP = 0.11  # Soldier's fire interval


def _scene(hit_mask, lag, start=1.0, hold=0.3, flash=0.06, aim_good=True, kill_last=False):
    """A spray: shots every STEP, hits per hit_mask; the X shows `lag` after each hit and stays
    `hold` s; every shot's muzzle flash hides the X for `flash` s (so it 'reappears' after it)."""
    shot_t = start + STEP * np.arange(len(hit_mask))
    t = np.arange(0, shot_t[-1] + 1.5, 1 / FPS)
    white = np.zeros_like(t)
    for st, h in zip(shot_t, hit_mask):
        if h:  # each new X starts bright and fades (recordings: a new X is 1.1-1.3x the fading one)
            on = (t >= st + lag) & (t < st + lag + hold)
            white[on] = np.maximum(white[on], 80.0 - 40.0 * (t[on] - st - lag) / hold)
    kill = np.zeros_like(t)
    if kill_last:
        k = shot_t[-1] + lag
        white[t >= k] = 0.0
        kill[(t >= k) & (t < k + 0.3)] = 0.9
    for st in shot_t:  # muzzle flash washes the X out
        white[(t >= st) & (t < st + flash)] = 0.0
    on = white >= 15
    # onsets as the detector reports them: every rise of the X (new X *and* reappearance after a flash)
    rises = np.flatnonzero(on[1:] & ~on[:-1]) + 1
    hits = [{"t": float(t[i]), "headshot": False, "kill": False} for i in rises]
    if kill_last:
        hits.append({"t": float(shot_t[-1] + lag), "headshot": False, "kill": True})
        hits.sort(key=lambda h: h["t"])
    shots = [{"t": float(s), "estimated": False} for s in shot_t]
    x = XTrace(t, white, np.zeros_like(t), JudgeParams(), kill=kill)
    truth = dict(zip(shot_t, hit_mask))

    def aim(ts: float) -> float:  # a reliable enemy finder: on target vs clearly beside it
        if not aim_good:
            return 0.35
        return 0.68 if truth[min(truth, key=lambda s: abs(s - ts))] else 0.08

    return shots, hits, x, aim


@pytest.mark.parametrize("lag", [0.05, 0.07, 0.14, 0.20])
def test_all_hit_spray_any_ping(lag):
    """Practice-range case: every shot hits; high ping must not turn the first or last one into a miss."""
    mask = [True] * 12
    shots, hits, x, aim = _scene(mask, lag)
    judge_hits(shots, hits, x, lag, aim=aim)
    assert [s["hit"] for s in shots] == mask


@pytest.mark.parametrize("lag", [0.07, 0.14, 0.20])
def test_misses_inside_a_spray_follow_the_aim(lag):
    """The X stays up across the misses (it lasts longer than the gap); the aim at the shot decides."""
    mask = [True, True, True, False, False, True, True, False, True, True]
    shots, hits, x, aim = _scene(mask, lag)
    judge_hits(shots, hits, x, lag, aim=aim)
    assert [s["hit"] for s in shots] == mask


def test_no_hitmarker_means_miss_even_on_target():
    shots, hits, x, _ = _scene([False] * 8, 0.07)
    judge_hits(shots, hits, x, 0.07, aim=lambda t: 0.68)
    assert not any(s["hit"] for s in shots)


def test_kill_skull_counts_as_the_killing_hit():
    """The elimination skull replaces the X on the killing shot."""
    mask = [True] * 6
    shots, hits, x, aim = _scene(mask, 0.14, kill_last=True)
    judge_hits(shots, hits, x, 0.14, aim=aim)
    assert [s["hit"] for s in shots] == mask
    assert shots[-1]["kill"]


def test_delay_follows_a_slow_ping_change():
    samples = [(t, 0.06) for t in np.linspace(0, 60, 30)] + [(t, 0.16) for t in np.linspace(240, 300, 30)]
    at = lag_track(samples, 0.1)
    assert at(30) == pytest.approx(0.06)
    assert at(270) == pytest.approx(0.16)
    assert at(150) == pytest.approx(0.1)  # nothing measured nearby -> the recording's overall delay


def test_burst_shots_start_when_the_counter_starts_flickering():
    """Unreadable counter from the first shot's muzzle flash: shots are placed from its start."""
    segs = [{"t": 0.0}, {"t": 1.00}, {"t": 1.02}, {"t": 1.113}, {"t": 1.14}, {"t": 1.18}]
    fire_at = local_fire_interval([], 0.11)
    # last readable number in segment 0, next readable number at 1.18, two shots in between
    ts = _place_burst(segs, 0, 1.18, 2, fire_at)
    assert ts == pytest.approx([1.00, 1.113], abs=1e-6)
    # a long unreadable stretch (background) keeps the placement from the end
    segs2 = [{"t": 0.0}, {"t": 0.3}, {"t": 0.9}, {"t": 1.25}]
    ts2 = _place_burst(segs2, 0, 1.25, 1, fire_at)
    assert ts2 == pytest.approx([1.25])
