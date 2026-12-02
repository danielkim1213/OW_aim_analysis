"""Stage E+F: aim metrics from the aim track (motion), shot/hit events and enemies.

Everything is in degrees / seconds, so numbers compare across resolutions.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from ow_aim.analysis.enemies import EnemyTrack
from ow_aim.analysis.events import Events
from ow_aim.analysis.pipeline import MotionResult


# --------------------------------------------------------------------------- sprays
@dataclass
class Spray:
    start: float
    end: float
    shots: list[int]  # indices into events.shots
    hits: int
    headshots: int

    @property
    def n(self) -> int:
        return len(self.shots)


def group_sprays(shots: list[dict], gap: float = 0.25) -> list[Spray]:
    """Consecutive shots closer than `gap` belong to one spray (Soldier fires every ~0.11 s)."""
    out: list[Spray] = []
    cur: list[int] = []
    for i, s in enumerate(shots):
        if cur and s["t"] - shots[cur[-1]]["t"] > gap:
            out.append(_spray(shots, cur))
            cur = []
        cur.append(i)
    if cur:
        out.append(_spray(shots, cur))
    return out


def _spray(shots, idx) -> Spray:
    return Spray(
        start=shots[idx[0]]["t"],
        end=shots[idx[-1]]["t"],
        shots=list(idx),
        hits=sum(1 for i in idx if shots[i]["hit"]),
        headshots=sum(1 for i in idx if shots[i]["headshot"]),
    )


# --------------------------------------------------------------------------- flicks
@dataclass
class Flick:
    t0: float
    t1: float
    amplitude: float  # degrees travelled
    peak_speed: float  # deg/s
    corrections: int  # extra sub-movements right after the flick
    settle: float  # s from the end of the main movement until the aim is still
    shot_delay: Optional[float] = None  # s from flick end to the next shot (if within 0.5 s)
    shot_hit: Optional[bool] = None
    # the first correction after the flick: back against it (went too far) or on along it (fell
    # short). None when the flick ended without a correction. Basis of the sensitivity advice.
    overshoot: Optional[bool] = None
    correction_deg: Optional[float] = None


def detect_flicks(
    motion: MotionResult,
    peak_min: float = 200.0,
    onset: float = 40.0,
    still: float = 15.0,
    min_amp: float = 4.0,
) -> list[Flick]:
    t, vy, vp = motion.angular_velocity()
    vy_raw, vp_raw = vy, vp
    q = motion.quality[motion.new]
    speed = np.hypot(vy, vp)
    # light smoothing (3 new frames) against single-frame estimation noise
    if len(speed) >= 3:
        speed = np.convolve(speed, np.ones(3) / 3, mode="same")
    dt = np.diff(t, prepend=t[0])
    flicks: list[Flick] = []
    i, n = 0, len(speed)
    while i < n:
        if speed[i] < onset:
            i += 1
            continue
        j = i
        while j < n and speed[j] >= onset:
            j += 1
        seg = slice(i, j)
        peak = float(speed[seg].max()) if j > i else 0.0
        amp = float(np.sum(speed[seg] * dt[seg]))
        if peak >= peak_min and amp >= min_amp and float(np.median(q[seg])) >= 0.5:
            # after the main movement (<= 0.4 s): corrective sub-movements until the aim is still
            end_t = t[j - 1]
            k = j
            corrections, moving, calm_since = 0, False, None
            first_corr: list[int] = []  # frames of the first corrective sub-movement
            while k < n and t[k] - end_t <= 0.4:
                if speed[k] >= 2 * still:
                    if not moving:
                        corrections += 1
                    moving, calm_since = True, None
                    if corrections == 1:
                        first_corr.append(k)
                elif speed[k] < still:
                    moving = False
                    calm_since = t[k] if calm_since is None else calm_since
                    if t[k] - calm_since >= 0.06:  # still for 60 ms -> settled
                        k = int(np.searchsorted(t, calm_since))
                        break
                elif moving and corrections == 1:
                    first_corr.append(k)
                k += 1
            settle = float(t[min(k, n - 1)] - end_t)
            f = Flick(float(t[i]), float(end_t), amp, peak, corrections, settle)
            if first_corr:
                main = np.array([np.sum(vy_raw[seg] * dt[seg]), np.sum(vp_raw[seg] * dt[seg])])
                fc = np.array(first_corr)
                corr = np.array([np.sum(vy_raw[fc] * dt[fc]), np.sum(vp_raw[fc] * dt[fc])])
                size = float(np.hypot(*corr))
                if size >= 0.3 and np.hypot(*main) > 0:
                    f.overshoot = bool(float(main @ corr) < 0)
                    f.correction_deg = size
            flicks.append(f)
            i = max(k, j)
        else:
            i = j
    return flicks


def attach_shots(flicks: list[Flick], shots: list[dict], window: float = 0.5) -> None:
    st = np.array([s["t"] for s in shots])
    for f in flicks:
        k = int(np.searchsorted(st, f.t1))
        if k < len(st) and st[k] - f.t1 <= window:
            f.shot_hit = bool(shots[k]["hit"])
            # a shot whose time was only estimated (counter unreadable) can't time the reaction
            f.shot_delay = None if shots[k].get("estimated") else float(st[k] - f.t1)


# --------------------------------------------------------------------------- tracking / recoil
def _crosshair_on_enemy(enemies: EnemyTrack, t: float, cx: float, cy: float, conf: float = 0.3) -> Optional[bool]:
    dets = [d for d in enemies.at(t) if not d.get("marker_only") and d.get("conf", 1.0) >= conf]
    if not dets:
        return None
    for d in dets:
        x, y, w, h = d["box"]
        if x <= cx <= x + w and y <= cy <= y + h:
            return True
    return False


def spray_tracking(sprays: list[Spray], motion: MotionResult, enemies: Optional[EnemyTrack], center, min_shots: int = 4) -> list[dict]:
    out = []
    t_all = motion.t
    for s in sprays:
        if s.n < min_shots:
            continue
        sel = (t_all >= s.start) & (t_all <= s.end + 0.05) & motion.new & motion.ok
        idx = np.flatnonzero(sel)
        if len(idx) < 4:
            continue
        dt = np.diff(t_all[idx], prepend=t_all[idx[0]] - 1 / 120)
        vy = motion.yaw_step[idx] / np.clip(dt, 1e-3, None)
        vp = motion.pitch_step[idx] / np.clip(dt, 1e-3, None)
        acc = np.hypot(np.diff(vy), np.diff(vp)) / np.clip(dt[1:], 1e-3, None)
        on = None
        if enemies is not None:
            flags = [_crosshair_on_enemy(enemies, float(t_all[i]), *center) for i in idx]
            known = [f for f in flags if f is not None]
            on = float(np.mean(known)) if len(known) >= max(3, len(idx) // 3) else None
        out.append({
            "start": s.start,
            "shots": s.n,
            "accuracy": s.hits / s.n,
            "on_target": on,
            "mean_speed": float(np.mean(np.hypot(vy, vp))),
            "jerkiness": float(np.median(acc)) if len(acc) else 0.0,  # deg/s^2, lower = smoother
        })
    return out


def spray_recoil(sprays: list[Spray], shots: list[dict], motion: MotionResult, min_shots: int = 6) -> list[dict]:
    """Net vertical view change during sprays where the player mostly stood still (high quality)."""
    out = []
    for s in sprays:
        if s.n < min_shots:
            continue
        sel = (motion.t >= s.start) & (motion.t <= s.end) & motion.new
        if sel.sum() < 4 or float(np.median(motion.quality[sel])) < 0.8:
            continue
        pitch = motion.pitch[sel]
        yaw = motion.yaw[sel]
        drift = float(pitch[-1] - pitch[0])
        tt = motion.t[sel] - s.start
        wander = float(np.std(yaw - np.polyval(np.polyfit(tt, yaw, 1), tt))) if len(tt) >= 3 else 0.0
        out.append({"start": s.start, "shots": s.n, "vertical_drift": drift, "per10": drift / s.n * 10, "horizontal_wander": wander,
                    "accuracy": s.hits / s.n})
    return out


# --------------------------------------------------------------------------- summary
def _pct(a, b):
    return a / b if b else None


@dataclass
class Report:
    summary: dict
    accuracy_by_shot: list[dict]
    flicks: list[dict]
    tracking: list[dict]
    recoil: list[dict]
    quality: dict
    feedback: list[dict] = field(default_factory=list)


def compute(motion: MotionResult, events: Events, enemies: Optional[EnemyTrack], center: tuple[float, float],
            obs_drop: Optional[float] = None) -> Report:
    shots = events.shots
    n = len(shots)
    hits = sum(s["hit"] for s in shots)
    heads = sum(s["headshot"] for s in shots)
    sprays = group_sprays(shots)

    # accuracy by position in spray
    buckets = [("1발째", 1, 1), ("2~5발", 2, 5), ("6~10발", 6, 10), ("11~20발", 11, 20), ("21발~", 21, 999)]
    pos_stats = []
    for label, lo, hi in buckets:
        idx = [i for sp in sprays for k, i in enumerate(sp.shots, start=1) if lo <= k <= hi]
        if idx:
            pos_stats.append({"label": label, "shots": len(idx), "accuracy": sum(shots[i]["hit"] for i in idx) / len(idx)})

    flicks = detect_flicks(motion)
    attach_shots(flicks, shots)
    with_shot = [f for f in flicks if f.shot_delay is not None]
    tracking = spray_tracking(sprays, motion, enemies, center)
    recoil = spray_recoil(sprays, shots, motion)

    def med(xs):
        xs = [x for x in xs if x is not None]
        return float(np.median(xs)) if xs else None

    summary = {
        "shots": n,
        "hits": hits,
        "headshots": heads,
        "accuracy": _pct(hits, n),
        "headshot_ratio": _pct(heads, hits),
        "sprays": len(sprays),
        "reloads": len(events.reloads),
        "first_shot_accuracy": next((b["accuracy"] for b in pos_stats if b["label"] == "1발째"), None),
        "flicks": len(flicks),
        "flick_amplitude_median": med([f.amplitude for f in flicks]),
        "flick_peak_speed_median": med([f.peak_speed for f in flicks]),
        "flick_corrections_mean": float(np.mean([f.corrections for f in flicks])) if flicks else None,
        "flick_settle_median": med([f.settle for f in flicks]),
        "flick_overshoot_share": _pct(sum(1 for f in flicks if f.overshoot), sum(1 for f in flicks if f.overshoot is not None)),
        "flick_corrected": sum(1 for f in flicks if f.overshoot is not None),
        "flick_correction_median": med([f.correction_deg for f in flicks]),
        "flick_to_shot_median": med([f.shot_delay for f in with_shot]),
        "flick_first_shot_accuracy": _pct(sum(1 for f in with_shot if f.shot_hit), len(with_shot)),
        "tracking_on_target": med([t["on_target"] for t in tracking]),
        "tracking_accuracy": _pct(sum(t["accuracy"] * t["shots"] for t in tracking), sum(t["shots"] for t in tracking)),
        "recoil_drift_per10": med([r["per10"] for r in recoil]),
        "recoil_sprays": len(recoil),
        "time_dead": float(sum(b - a for a, b in events.dead)),
    }
    quality = {
        "obs_drop_ratio": obs_drop,
        "duplicate_ratio": motion.info.get("duplicate_ratio"),
        "motion_ok_ratio": motion.info.get("ok_ratio"),
        "motion_quality": motion.info.get("median_quality"),
        "ocr_agreement": events.info.get("ocr_agreement"),
        # new frames per second of video actually processed (only the firing windows when idle time was skipped)
        "effective_fps": (motion.info.get("new_frames", 0) / (motion.info.get("covered_s") or float(motion.t[-1] - motion.t[0]) or 1.0))
        if len(motion.t) > 1 else None,
    }
    rep = Report(
        summary=summary,
        accuracy_by_shot=pos_stats,
        flicks=[asdict(f) for f in flicks],
        tracking=tracking,
        recoil=recoil,
        quality=quality,
    )
    rep.feedback = feedback(rep)
    return rep


# --------------------------------------------------------------------------- feedback
def feedback(rep: Report) -> list[dict]:
    """Plain-language tips from the numbers. Each tip says what was measured and why it matters."""
    s, q = rep.summary, rep.quality
    tips: list[dict] = []

    def tip(kind, title, text, experimental=False):
        tips.append({"kind": kind, "title": title, "text": text, "experimental": experimental})

    if q.get("obs_drop_ratio") and q["obs_drop_ratio"] > 0.05:
        tip("warn", "녹화 품질 주의", f"OBS가 놓친 프레임이 {q['obs_drop_ratio'] * 100:.1f}%예요. 반응 속도 같은 시간 지표는 덜 정확할 수 있어요.")
    acc = s.get("accuracy")
    pos = {b["label"]: b["accuracy"] for b in rep.accuracy_by_shot}
    if acc is not None and pos.get("1발째") is not None and pos.get("11~20발") is not None:
        drop = pos["1발째"] - pos["11~20발"]
        if drop > 0.12:
            tip("improve", "연사 후반 명중률 하락",
                f"첫 발 명중률 {pos['1발째'] * 100:.0f}% → 11~20발째 {pos['11~20발'] * 100:.0f}%. 긴 연사에서 조준이 흐트러져요. "
                "반동 제어 연습이나 짧게 끊어 쏘기(버스트)를 섞어 보세요.")
    r = s.get("recoil_drift_per10")
    if r is not None and s.get("recoil_sprays", 0) >= 10:
        # in a match the view also moves to follow targets, so this is only indicative
        note = " (경기 중 값이라 참고용 — 정확한 반동 분석은 연습장에서 마우스를 고정하고 연사한 영상으로 해요)"
        if r > 0.6:
            tip("improve", "반동 보정 부족 가능성", f"제자리 연사 중 조준점이 10발당 중간값 {r:.1f}° 위로 올라가요. 연사 중 마우스를 조금 더 아래로 당겨 보세요.{note}")
        elif r < -0.6:
            tip("improve", "반동 과보정 가능성", f"제자리 연사 중 조준점이 10발당 중간값 {abs(r):.1f}° 아래로 내려가요.{note}")
        else:
            tip("good", "반동 제어는 무난해 보여요", f"제자리 연사 중 수직 흔들림이 10발당 중간값 {r:+.1f}°예요.{note}")
    c = s.get("flick_corrections_mean")
    if c is not None and s.get("flicks", 0) >= 10 and c >= 1.5:
        tip("improve", "플릭 후 보정이 많아요",
            f"플릭 한 번에 평균 {c:.1f}번의 미세 보정이 이어져요. 플릭 끝을 부드럽게 감속하는 연습(연습장 정지 봇)이 도움이 돼요.")
    d = s.get("flick_to_shot_median")
    if d is not None and d > 0.18:
        tip("improve", "플릭 후 사격까지 시간", f"플릭이 끝나고 첫 발까지 중간값 {d * 1000:.0f}ms 걸려요. 조준이 닿는 순간 쏘는 연습을 해 보세요.")
    hr = s.get("headshot_ratio")
    if hr is not None and s.get("hits", 0) >= 50:
        # same scale as the grades (tiers.py): below Platinum = below the average Soldier player
        from ow_aim.analysis.tiers import LADDERS

        lad = LADDERS["headshot_ratio"]
        if hr < lad[2]:
            tip("improve", "헤드 비율이 낮아요", f"명중 중 헤드샷이 {hr * 100:.1f}%예요(솔저 평균 약 6%). "
                "이동하면서 조준점을 머리 높이에 두는 습관을 들여 보세요.")
        elif hr >= lad[5]:
            tip("good", "헤드샷 비율 좋음", f"명중 중 헤드샷이 {hr * 100:.1f}%예요(솔저 평균 약 6%).")
    on = s.get("tracking_on_target")
    if on is not None and on < 0.5:
        tip("improve", "트래킹 유지", f"연사 중 조준점이 적 위에 있는 시간이 {on * 100:.0f}%예요(실험적 지표). 움직이는 봇 트래킹 연습을 추천해요.",
            experimental=True)
    if not tips:
        tip("good", "특별한 약점이 보이지 않아요", "녹화를 더 쌓으면 경기 간 비교로 더 자세히 볼 수 있어요.")
    return tips
