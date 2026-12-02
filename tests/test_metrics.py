import numpy as np

from ow_aim.analysis.events import Events
from ow_aim.analysis.metrics import compute, detect_flicks, group_sprays
from ow_aim.analysis.pipeline import MotionResult
from ow_aim.analysis.report import build_html, per_minute_accuracy


def _motion(yaw_steps, fps=125.0):
    n = len(yaw_steps)
    m = MotionResult(
        t=np.arange(n) / fps, new=np.ones(n, bool), yaw_step=np.asarray(yaw_steps, np.float32),
        pitch_step=np.zeros(n, np.float32), roll_step=np.zeros(n, np.float32), ok=np.ones(n, bool),
        inliers=np.full(n, 150, np.int16), tracked=np.full(n, 160, np.int16), mad=np.ones(n, np.float32),
    )
    m.integrate()
    m.info = {"duplicate_ratio": 0.0, "ok_ratio": 1.0, "median_quality": 0.94, "new_frames": n}
    return m


def _shot(t, hit=False, head=False):
    return {"t": t, "ammo_before": 30, "ammo_after": 29, "hit": hit, "headshot": head, "hit_t": t + 0.06 if hit else None}


def test_group_sprays():
    shots = [_shot(0.0), _shot(0.11, True), _shot(0.22), _shot(1.0, True), _shot(1.11, True, True)]
    sp = group_sprays(shots)
    assert [s.n for s in sp] == [3, 2]
    assert sp[1].hits == 2 and sp[1].headshots == 1


def test_detect_flick_with_correction():
    fps = 125.0
    steps = np.zeros(200)
    # 40 deg flick in 0.12 s (minimum-jerk), then a small correction, then still
    k = np.arange(15)
    s = k / 14
    prof = 30 * s**2 - 60 * s**3 + 30 * s**4  # derivative of min-jerk, integrates to 1
    steps[50:65] = 40 * prof / prof.sum()
    steps[70:74] = -0.6  # corrective movement back
    flicks = detect_flicks(_motion(steps, fps))
    assert len(flicks) == 1
    f = flicks[0]
    assert abs(f.amplitude - 40) < 4 and f.peak_speed > 300
    assert f.corrections == 1
    assert f.overshoot is True and 1.5 < f.correction_deg < 3.5  # corrected back: went too far


def test_flick_falling_short_is_not_overshoot():
    fps = 125.0
    steps = np.zeros(200)
    k = np.arange(15)
    s = k / 14
    prof = 30 * s**2 - 60 * s**3 + 30 * s**4
    steps[50:65] = 40 * prof / prof.sum()
    steps[70:74] = 0.6  # a second push the same way
    f = detect_flicks(_motion(steps, fps))[0]
    assert f.overshoot is False


def test_compute_and_report_html():
    steps = np.zeros(1500)
    steps[100:115] = 2.5
    shots = [_shot(1.0 + 0.11 * i, hit=i % 2 == 0, head=i == 4) for i in range(12)] + [_shot(5.0 + 0.11 * i, hit=True) for i in range(6)]
    ev = Events(shots=shots, reloads=[], hits=[], dead=[], ammo_track={"t": [], "value": []}, info={"ocr_agreement": 0.97})
    rep = compute(_motion(steps), ev, None, (500, 320), 0.0)
    assert rep.summary["shots"] == 18 and rep.summary["hits"] == 12
    assert rep.summary["sprays"] == 2
    assert rep.accuracy_by_shot[0]["label"] == "1발째" and rep.accuracy_by_shot[0]["accuracy"] == 1.0
    html = build_html(rep, "OW_test.mkv", {"started_at": "2026-11-30T19:04:42-05:00", "duration_s": 300}, per_minute_accuracy(shots, 1))
    assert "명중률" in html and "<svg" in html and "OW_test.mkv" in html
    assert "<script>" in html and "textContent" in html  # labels inserted safely
    assert rep.feedback  # always at least one tip


def test_tiers_and_sensitivity_advice():
    from ow_aim.analysis.sensitivity import advise, cm_per_360
    from ow_aim.analysis.tiers import grade, overall

    g = grade("accuracy", 0.40, 500)
    assert g.name == "다이아몬드" and abs(g.next_gap - 0.02) < 1e-9
    assert grade("accuracy", 0.40, 20) is None  # too few shots for a grade
    assert grade("accuracy", 0.10, 500).name == "브론즈" and grade("accuracy", 0.60, 500).next_name is None
    tot = overall([g, grade("headshot_ratio", 0.073, 300), grade("first_shot_accuracy", 0.42, 100)])
    assert tot.name == "다이아몬드"
    assert abs(cm_per_360(5.0, 800) - 34.6) < 0.1
    s = {"flick_overshoot_share": 0.7, "flick_corrected": 60, "flick_correction_median": 3.0, "flick_amplitude_median": 35.0}
    a = advise(s, 5.0, 800)
    assert a["verdict"] == "lower" and a["suggested"] == 4.5
    assert advise(s | {"flick_overshoot_share": 0.3})["verdict"] == "keep"
    assert advise(s | {"flick_corrected": 5})["verdict"] == "unknown"
