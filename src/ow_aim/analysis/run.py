"""Run all analysis stages for one recording, with per-stage caching in <video>.analysis/.

With skip_idle (default) a cheap keyframe pre-scan of the ammo counter finds when the player was
shooting; the expensive per-frame passes then only process those windows (+1.5 s before for the
flick onto the target, +0.5 s after).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ow_aim.analysis.combined import analyze_combined
from ow_aim.analysis.enemies import (
    ENEMIES_VERSION,
    EnemyTrack,
    current_detector,
    detect_enemies,
    enemies_cache_path,
    load_enemies,
    save_enemies,
)
from ow_aim.analysis.events import (
    EVENTS_VERSION,
    Events,
    HudSignals,
    collect_hud_signals,
    events_cache_path,
    extract_events,
    load_signals,
    read_max_ammo,
    save_signals,
    signals_cache_path,
    signals_current,
)
from ow_aim.analysis.hitjudge import aim_prior
from ow_aim.analysis.highlights import highlights_current, make_highlights
from ow_aim.analysis.hud import AmmoGeometry, locate_ammo_geometry
from ow_aim.analysis.metrics import Report, compute
from ow_aim.analysis.pipeline import MOTION_VERSION, MotionResult, get_motion, motion_cache_path
from ow_aim.analysis.recording import Recording, load_recording
from ow_aim.analysis.report import write_report
from ow_aim.analysis.windows import FiringWindows, find_firing_windows

Progress = Callable[[float, str], None]
Spans = Optional[list[tuple[float, float]]]


@dataclass
class Analysis:
    rec: Recording
    motion: MotionResult
    events: Events
    enemies: Optional[EnemyTrack] = None
    report: Optional[Report] = None
    report_path: Optional[Path] = None
    windows: Optional[FiringWindows] = None


def _sub(progress: Progress, lo: float, hi: float) -> Progress:
    return lambda f, m: progress(lo + (hi - lo) * f, m)


def _spans_key(spans: Spans):
    return [list(x) for x in spans] if spans is not None else None


def get_windows(rec: Recording, geo: AmmoGeometry, max_ammo: int, force: bool = False,
                progress: Progress = lambda f, m: None) -> FiringWindows:
    path = rec.analysis_dir / "windows.json"
    if path.exists() and not force:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if d.get("info", {}).get("method") == "ammo_scan":
                return FiringWindows([tuple(x) for x in d["spans"]], d.get("info", {}))
        except (OSError, ValueError, KeyError):
            pass
    fw = find_firing_windows(rec, geo, max_ammo, progress=progress)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"spans": [list(x) for x in fw.spans], "info": fw.info}), encoding="utf-8")
    return fw


def get_events(
    rec: Recording,
    motion: MotionResult,
    force: bool = False,
    progress: Progress = lambda f, m: None,
    spans: Spans = None,
    geo: Optional[AmmoGeometry] = None,
    max_ammo: Optional[int] = None,
    sig: Optional[HudSignals] = None,
    enemies: Optional[EnemyTrack] = None,
) -> Events:
    """sig: HUD signals already computed (combined pass); otherwise loaded from cache or computed.
    enemies: found enemies; where the crosshair was at each shot helps decide which shots hit."""
    path = events_cache_path(rec)
    aim_key = [enemies.detector, ENEMIES_VERSION] if enemies is not None else None
    if path.exists() and not force:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            info = d.get("info", {})
            if d.get("version") == EVENTS_VERSION and info.get("spans") == _spans_key(spans) and info.get("aim_key") == aim_key:
                return Events.from_json(d)
        except (OSError, ValueError, KeyError):
            pass
    if rec.ammo_rect is None:
        raise ValueError("이 녹화에는 탄창 영역이 없어서 사격을 분석할 수 없어요.")
    sig_path = signals_cache_path(rec)
    if sig is None and sig_path.exists() and not force:
        try:
            cached = load_signals(sig_path)  # HUD signals don't depend on event-extraction settings
            if cached.info.get("spans") == _spans_key(spans) and signals_current(cached):
                sig = cached
        except (OSError, ValueError, KeyError):
            sig = None
    if sig is None:
        sig, geo = collect_hud_signals(rec, progress=progress, spans=spans, geo=geo)
        save_signals(sig, sig_path)
    if geo is None:
        geo = locate_ammo_geometry(rec.video, rec.ammo_rect)
    if max_ammo is None:
        max_ammo = read_max_ammo(rec, geo) or 30
    # which HUD frames carry new content: match by timestamp (both passes saw the same frames)
    new_t = np.round(motion.t[motion.new], 4)
    new = np.isin(np.round(sig.t, 4), new_t)
    aim = None
    if enemies is not None:
        cam = rec.camera()
        aim = aim_prior(enemies, (cam.cx, cam.cy), cam.focal_px)
    ev = extract_events(sig, new, max_ammo, aim=aim)
    ev.info["spans"] = _spans_key(spans)
    ev.info["aim_key"] = aim_key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ev.to_json(), ensure_ascii=False), encoding="utf-8")
    return ev


def get_combined(
    rec: Recording, spans: list[tuple[float, float]], geo: Optional[AmmoGeometry], force: bool = False,
    progress: Progress = lambda f, m: None,
) -> tuple[MotionResult, HudSignals, EnemyTrack, bool]:
    """View rotation + HUD + enemies for the firing windows with one decode.

    Uses the three caches when all of them match these windows; returns (..., fresh).
    When only the enemy detector changed (a newly trained model), only the enemies are redone.
    """
    key = _spans_key(spans)
    if not force:
        try:
            m = MotionResult.load(motion_cache_path(rec))
            sig = load_signals(signals_cache_path(rec))
        except (OSError, ValueError, KeyError):
            m = sig = None
        if (m is not None and sig is not None and m.info.get("version") == MOTION_VERSION
                and m.info.get("spans") == key and sig.info.get("spans") == key):
            fresh = False
            if not signals_current(sig):  # made by an older HUD pass: redo just that one
                sig, _ = collect_hud_signals(rec, progress=_sub(progress, 0.0, 0.5), spans=spans, geo=geo)
                save_signals(sig, signals_cache_path(rec))
                fresh = True
            en = get_enemies(rec, m, progress=_sub(progress, 0.5, 1.0), spans=spans)
            return m, sig, en, fresh
    m, sig, en = analyze_combined(rec, spans, geo, progress=progress)
    m.save(motion_cache_path(rec))
    save_signals(sig, signals_cache_path(rec))
    save_enemies(en, enemies_cache_path(rec))
    return m, sig, en, True


def get_enemies(
    rec: Recording, motion: MotionResult, force: bool = False, progress: Progress = lambda f, m: None, spans: Spans = None
) -> EnemyTrack:
    path = enemies_cache_path(rec)
    if path.exists() and not force:
        try:
            tr = load_enemies(path)
            if (tr.info.get("version") == ENEMIES_VERSION and tr.info.get("spans") == _spans_key(spans)
                    and tr.detector == current_detector()[1]):
                return tr
        except (OSError, ValueError, KeyError):
            pass
    tr = detect_enemies(rec, motion.t[motion.new], progress=progress, spans=spans)
    tr.info["spans"] = _spans_key(spans)
    save_enemies(tr, path)
    return tr


def aim_settings() -> dict:
    """The player's in-game sensitivity and mouse DPI (settings page), for the sensitivity advice."""
    try:
        from ow_aim.core.config import Config

        cfg = Config()
        return {"sensitivity": cfg.get("aim.sensitivity"), "dpi": cfg.get("aim.dpi")}
    except Exception:  # noqa: BLE001 - no settings file (e.g. tests): advice without numbers
        return {}


def report_path(video: Path | str) -> Path:
    v = Path(video)
    return v.with_name(v.stem + ".analysis") / "report.html"


def analyze(
    video: Path | str,
    force: bool = False,
    progress: Progress = lambda f, m: None,
    skip_idle: bool = True,
    clips: bool = True,
) -> Analysis:
    """clips: also (re)make the replay clips when the results they show changed."""
    rec = load_recording(video)
    spans: Spans = None
    windows = None
    geo = None
    max_ammo = None
    if rec.ammo_rect is not None:
        progress(0.0, "사격 구간 찾는 중…")
        geo = locate_ammo_geometry(rec.video, rec.ammo_rect)
        max_ammo = read_max_ammo(rec, geo) or 30
        if skip_idle:
            windows = get_windows(rec, geo, max_ammo, force=force, progress=_sub(progress, 0.02, 0.1))
            spans = windows.spans
    if spans is not None:
        # firing windows: decode once, run all three per-frame analyses together
        motion, sig, enemies, fresh = get_combined(rec, spans, geo, force=force, progress=_sub(progress, 0.1, 0.95))
        events = get_events(rec, motion, force=force or fresh, spans=spans, geo=geo, max_ammo=max_ammo, sig=sig,
                            enemies=enemies)
    else:
        progress(0.1, "시점 회전 계산 중…")
        motion = get_motion(rec, force=force, progress=_sub(progress, 0.1, 0.4), spans=spans)
        enemies = get_enemies(rec, motion, force=force, progress=_sub(progress, 0.4, 0.7), spans=spans)
        events = get_events(rec, motion, force=force, progress=_sub(progress, 0.7, 0.97), spans=spans, geo=geo,
                            max_ammo=max_ammo, enemies=enemies)
    progress(0.97, "지표 계산 중…")
    cam = rec.camera()
    rep = compute(motion, events, enemies, (cam.cx, cam.cy), rec.obs_drop_ratio)
    if windows is not None:
        rep.quality["analysed_ratio"] = windows.covered_s / max(1e-6, rec.duration_s or windows.covered_s)
    out = write_report(rep, events.shots, report_path(rec.video), rec.video.name, rec.meta, aim_settings())
    (rec.analysis_dir / "metrics.json").write_text(
        json.dumps({"summary": rep.summary, "quality": rep.quality, "feedback": rep.feedback,
                    "accuracy_by_shot": rep.accuracy_by_shot}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    try:
        key = [p.stat().st_mtime_ns if p.exists() else None for p in (events_cache_path(rec), enemies_cache_path(rec))]
        if clips and not highlights_current(rec.analysis_dir, key):
            make_highlights(rec, motion, events, enemies, progress=_sub(progress, 0.97, 1.0), key=key)
    except Exception as e:  # replay clips are a bonus; never lose the analysis over them
        import logging

        logging.getLogger(__name__).exception("highlight clips failed: %s", e)
    progress(1.0, "완료")
    return Analysis(rec, motion, events, enemies, rep, out, windows)


def build_highlights(video: Path | str, progress: Progress = lambda f, m: None) -> Path:
    """Replay clips (and an up-to-date report) for a recording.

    Same as analyze() without force: cached stages are reused, only what changed is recomputed
    (e.g. events after a detection update), then the clips are rendered. Returns the report path.
    """
    return analyze(video, progress=progress).report_path


if __name__ == "__main__":
    import sys
    import time

    t0 = time.time()
    a = analyze(sys.argv[1], force="--force" in sys.argv, skip_idle="--full" not in sys.argv,
                progress=lambda f, m: print(f"{f * 100:5.1f}% {m}", flush=True))
    print(json.dumps(a.report.summary, ensure_ascii=False, indent=1))
    if a.windows:
        print("windows:", json.dumps(a.windows.info))
    print(f"total {time.time() - t0:.0f}s  report: {a.report_path}")
