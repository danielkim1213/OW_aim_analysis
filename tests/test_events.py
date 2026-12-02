import math

import cv2
import numpy as np
import pytest

from ow_aim.analysis.events import HudSignals, _onsets, decode_ammo, extract_events, normalize_read, segment_weight
from ow_aim.analysis.hud import AmmoGeometry, HitmarkerProbe, shifted, sub, white_strokes


def _ammo_truth(seed=0):
    """True ammo per segment: sprays of a few shots, reloads, idle segments (stay)."""
    rng = np.random.default_rng(seed)
    v, out = 30, []
    for _ in range(600):
        r = rng.random()
        if v == 0 or (r < 0.03 and v < 30):
            v = 30
        elif r < 0.55 and v > 0:
            v -= 1
        out.append(v)
    return out


def test_decode_ammo_repairs_noisy_reads():
    rng = np.random.default_rng(1)
    truth = _ammo_truth()
    obs, n = [], []
    for v in truth:
        r = rng.random()
        if r < 0.25:
            obs.append(None)  # unread flicker
        elif r < 0.31:
            obs.append(int(rng.integers(0, 31)))  # misread
        else:
            obs.append(v)
        n.append(int(rng.integers(1, 12)))
    path = np.array(decode_ammo(obs, 30, [segment_weight(k) for k in n]))
    truth = np.array(truth)
    read = np.array([o is not None for o in obs])
    # values right wherever something was read (unread stretches leave the shot position ambiguous)
    assert np.mean(path[read] == truth[read]) > 0.94  # 6% of reads are deliberately wrong
    # and the number of shots matches
    shots = lambda p: int(np.sum(np.clip(p[:-1] - p[1:], 0, None) * (p[1:] < p[:-1])))  # noqa: E731
    assert abs(shots(path) - shots(truth)) <= 0.02 * shots(truth)


def test_normalize_read():
    assert normalize_read(301, 30) == 30  # '|' separator read as a trailing 1
    assert normalize_read(201, 30) == 20
    assert normalize_read(25, 30) == 25
    assert normalize_read(78, 30) is None
    assert normalize_read(None, 30) is None


def test_onsets_detect_retriggers_on_top_of_fading_marker():
    fps = 125
    t = np.arange(0, 1.2, 1 / fps)
    x = np.zeros_like(t)
    hits = [0.10, 0.21, 0.32, 0.70]  # three back-to-back hits, then one more
    for h in hits:
        k = t >= h
        x = np.maximum(x, np.where(k, 100 * np.exp(-(t - h) / 0.08), 0))
    x += np.random.default_rng(0).normal(0, 2, len(t))
    got = t[_onsets(t, x, np.ones(len(t), bool), 18, 14, 0.3)]
    assert len(got) == len(hits)
    assert np.allclose(got, hits, atol=1.5 / fps)


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(40, 160, (200, 200, 3), dtype=np.uint8), (9, 9), 0)
    return img


def test_hitmarker_probe_white_and_red():
    probe = HitmarkerProbe(100, 100)
    bg = _scene()
    plain = probe.measure(probe.window(bg))
    white = bg.copy()
    for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        cv2.line(white, (100 + 10 * dx, 100 + 10 * dy), (100 + 42 * dx, 100 + 42 * dy), (245, 245, 245), 3)
    red = bg.copy()
    for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        cv2.line(red, (100 + 12 * dx, 100 + 12 * dy), (100 + 62 * dx, 100 + 62 * dy), (110, 60, 255), 3)
    w_plain, r_plain, k_plain = plain
    w_white, _, k_white = probe.measure(probe.window(white))
    _, r_red, k_red = probe.measure(probe.window(red))
    assert abs(w_plain) < 10 and abs(r_plain) < 10
    assert w_white > 60
    assert r_red > 60
    # the kill skull: a filled pink shape over the crosshair; an X alone covers little of it
    skull = bg.copy()
    cv2.circle(skull, (100, 100), 28, (110, 70, 245), -1)
    assert probe.measure(probe.window(skull))[2] > 0.8
    assert max(k_plain, k_white, k_red) < 0.4
    # a crosshair "+" (horizontal/vertical) must not look like a hitmarker
    plus = bg.copy()
    cv2.line(plus, (60, 100), (140, 100), (80, 255, 80), 3)
    cv2.line(plus, (100, 60), (100, 140), (80, 255, 80), 3)
    assert probe.measure(probe.window(plus))[0] < 10


def test_ammo_alignment_follows_hud_sway():
    def hud(dx, dy, text="30"):
        img = np.full((96, 142), 70, np.uint8)
        cv2.putText(img, "21", (38 + dx, 66 + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        cv2.putText(img, text, (82 + dx, 66 + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        return img

    ref = white_strokes(hud(0, 0)).astype(np.float32)
    maximum = (78, 40, 40, 32)
    geo = AmmoGeometry(current=(34, 40, 40, 32), maximum=maximum, template=sub(ref, maximum).copy())
    for dx, dy in ((0, 0), (-9, 3), (6, -5)):
        gx, gy, score = geo.align(white_strokes(hud(dx, dy)))
        assert (gx, gy) == (dx, dy) and score > 0.8
        assert shifted(geo.current, gx, gy, (96, 142)) is not None


def _spray_signals(shot_times, hit_after, lag, fps=240, dur=None):
    """Ammo segments for these shots + a white X `lag` after each shot index in hit_after."""
    t = np.arange(0, dur or (shot_times[-1] + 0.8), 1 / fps)
    segs, val = [{"t": 0.0, "n": 40, "value": 30, "conf": 0.9, "blank": False}], 30
    for st in shot_times:
        val -= 1
        segs.append({"t": st, "n": 20, "value": val, "conf": 0.9, "blank": False})
    hw = np.zeros(len(t), np.float32)
    for k in hit_after:
        h = shot_times[k] + lag
        hw = np.maximum(hw, np.where(t >= h, 90 * np.exp(-(t - h) / 0.08), 0).astype(np.float32))
    return HudSignals(t=t, hm_white=hw, hm_red=np.zeros_like(hw), hud_level=np.full(len(t), 150, np.float32), segments=segs)


def test_extract_events_end_to_end_synthetic():
    # ammo 30 -> 24: a spray every 0.11 s with hits after shots 2 and 4, then a single tap that hits
    # (the tap settles the X delay: 60 ms here, not 60 + 110 ms)
    shot_times = [0.2 + 0.11 * k for k in range(5)] + [1.4]
    sig = _spray_signals(shot_times, (1, 3, 5), 0.06)
    ev = extract_events(sig, np.ones(len(sig.t), bool), 30)
    assert len(ev.shots) == 6
    assert [s["hit"] for s in ev.shots] == [False, True, False, True, False, True]
    assert ev.info["typical_hit_lag_s"] == pytest.approx(0.06, abs=0.01)


def test_late_hitmarker_is_not_given_to_the_next_shot():
    """Practice range: the X shows ~0.14 s after the shot, more than one fire interval (0.11 s).
    Matching to the latest shot before the X made the first shot of every spray a miss."""
    spray = [0.3 + 0.11 * k for k in range(12)]  # every shot hits
    taps = [2.5, 3.2]  # single taps that hit
    sig = _spray_signals(spray + taps, range(14), 0.14, dur=4.0)
    ev = extract_events(sig, np.ones(len(sig.t), bool), 30)
    assert len(ev.shots) == 14
    assert all(s["hit"] for s in ev.shots), "".join("o" if s["hit"] else "." for s in ev.shots)
    assert ev.info["typical_hit_lag_s"] == pytest.approx(0.14, abs=0.01)
    assert all(abs(s["hit_t"] - s["t"] - 0.14) < 0.02 for s in ev.shots)


def test_estimate_hit_lag_prefers_the_delay_lone_shots_show():
    from ow_aim.analysis.events import estimate_hit_lag

    shots = np.array([0.0, 0.11, 0.22, 0.33, 1.0])
    hits = shots + 0.15
    assert estimate_hit_lag(hits, shots) == pytest.approx(0.15, abs=0.005)
    assert estimate_hit_lag(np.array([]), shots) == 0.06  # nothing to go on: fallback


def test_single_frame_spike_is_not_a_headshot():
    # an enemy outline sweeping across the crosshair diagonals: one frame, then gone
    t = np.arange(0, 0.5, 1 / 125)
    x = np.zeros_like(t)
    x[20] = 30.0
    new = np.ones(len(t), bool)
    assert _onsets(t, x, new, 25, 15, 0.15, persist=3) == []
    # a real marker stays up for ~0.12 s
    y = np.zeros_like(t)
    y[20:35] = 40.0 * np.exp(-np.arange(15) / 20)
    assert _onsets(t, y, new, 25, 15, 0.15, persist=3) == [20]


def test_fire_rate_buff_is_measured_not_assumed():
    """A fire-rate buff (e.g. Kiriko's ultimate): shots every 0.085 s instead of 0.11 s."""
    from ow_aim.analysis.events import local_fire_interval

    step = 0.085
    fps = 240
    t = np.arange(0, 4.0, 1 / fps)
    # 30 -> 18 readable shot by shot, then 1 s unreadable (6 shots), then 12
    segs = [{"t": 0.0, "n": 200, "value": 30, "conf": 0.9, "blank": False}]
    times = [1.0 + step * i for i in range(12)]
    for i, ts in enumerate(times):
        segs.append({"t": ts, "n": 20, "value": 29 - i, "conf": 0.9, "blank": False})
    segs.append({"t": times[-1] + step, "n": 3, "value": None, "conf": 0.0, "blank": False})
    segs.append({"t": times[-1] + 7 * step, "n": 60, "value": 12, "conf": 0.9, "blank": False})
    hw = np.zeros(len(t), np.float32)
    for ts in times:  # every readable shot hits, markers 50 ms later, back to back
        hw = np.maximum(hw, np.where(t >= ts + 0.05, 90 * np.exp(-(t - ts - 0.05) / 0.06), 0).astype(np.float32))
    sig = HudSignals(t=t, hm_white=hw, hm_red=np.zeros_like(hw), hud_level=np.full(len(t), 150, np.float32), segments=segs)
    ev = extract_events(sig, np.ones(len(t), bool), 30)
    assert len(ev.shots) == 18
    est = [s["t"] for s in ev.shots if s.get("estimated")]
    assert len(est) == 6 and np.allclose(np.diff(est), step, atol=0.005)  # spaced at the measured rate
    assert sum(s["hit"] for s in ev.shots) == 12  # 0.085 s apart hits are not merged into one
    assert abs(local_fire_interval(times, 0.11)(1.5) - step) < 0.003


def test_reload_with_ammo_left_is_not_a_run_of_shots():
    """19 left, reload: the muzzle flash cuts the counter into dozens of unreadable bits before the
    30 shows. The count must jump 19 -> 30, not run down to 0 first (19 fake shots)."""
    obs = [20] * 3 + [19] * 3 + [None] * 40 + [30] * 3
    times = [0.0, 0.1, 0.2, 0.3, 0.35, 0.4] + [0.45 + 0.005 * i for i in range(40)] + [0.7, 0.8, 0.9]
    weights = [1.0] * 6 + [0.25] * 40 + [1.0] * 3
    path = decode_ammo(obs, 30, weights, times=times)
    drops = sum(max(0, int(a) - int(b)) for a, b in zip(path[:-1], path[1:]))
    assert drops == 1  # only the real 20 -> 19 shot
    assert int(path[-1]) == 30 and min(int(v) for v in path) == 19
