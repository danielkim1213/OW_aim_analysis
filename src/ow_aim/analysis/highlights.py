"""Replay clips: the best, a typical and the worst shooting scene, slowed down with an aim HUD.

Each clip is rendered once after the analysis (OpenCV/PIL drawing, H.264 MP4) so the app only
has to play a file. The overlay shows what the numbers are made of: where the enemies and their
heads were, how far the crosshair was from them (degrees), aim speed, and every shot's result.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import av
import cv2
import numpy as np

from ow_aim.analysis.enemies import EnemyTrack
from ow_aim.analysis.events import Events
from ow_aim.analysis.metrics import group_sprays
from ow_aim.analysis.pipeline import MotionResult
from ow_aim.analysis.recording import Recording
from ow_aim.analysis.video import crop, iter_frames

LABELS = {"best": "가장 잘 쏜 장면", "mid": "중간 장면", "worst": "가장 못 쏜 장면"}
SLOW = 4  # 240 fps recording written at 60 fps


@dataclass
class Scene:
    kind: str  # best / mid / worst
    start: float
    end: float
    first_shot: float
    last_shot: float
    shots: int
    hits: int
    headshots: int
    score: float
    file: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return LABELS[self.kind]


def pick_scenes(events: Events, duration: float, min_shots: int = 5, pre: float = 1.5, post: float = 0.6) -> list[Scene]:
    shots = events.shots
    sprays = [s for s in group_sprays(shots) if s.n >= min_shots]
    if len(sprays) < 3:
        sprays = [s for s in group_sprays(shots) if s.n >= 3]
    if not sprays:
        return []

    def score(sp) -> float:
        return (sp.hits + 0.5 * sp.headshots) / sp.n

    ranked = sorted(sprays, key=lambda sp: (score(sp), sp.n))
    picks = {"worst": ranked[0], "best": ranked[-1]}
    if len(ranked) >= 3:
        rest = ranked[1:-1]
        med = float(np.median([score(sp) for sp in ranked]))
        picks["mid"] = min(rest, key=lambda sp: (abs(score(sp) - med), -sp.n))
    out = []
    for kind in ("best", "mid", "worst"):
        sp = picks.get(kind)
        if sp is None:
            continue
        out.append(Scene(
            kind=kind, start=max(0.0, sp.start - pre), end=min(duration, sp.end + post),
            first_shot=sp.start, last_shot=sp.end, shots=sp.n, hits=sp.hits, headshots=sp.headshots,
            score=round(score(sp), 3),
        ))
    return out


# --------------------------------------------------------------------------- overlay drawing
def _font(size: int):
    from PIL import ImageFont

    for name in ("malgunbd.ttf", "malgun.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


COL_HEAD = (255, 216, 64)  # RGB, cyan-ish would clash with ally outlines; warm yellow reads on any map
COL_BODY = (255, 140, 60)
COL_HIT = (240, 240, 240)
COL_HEADSHOT = (255, 70, 110)
COL_MISS = (140, 146, 160)
COL_PANEL = (14, 16, 20)


def _deg(px: float, focal: float) -> float:
    return math.degrees(math.atan(px / focal))


def _nearest_enemy(dets: list[dict], cx: float, cy: float):
    best = None
    for d in dets:
        if d.get("marker_only") or d.get("conf", 1.0) < 0.3:
            continue
        hx, hy = d["head"]
        dh = math.hypot(hx - cx, hy - cy)
        x, y, w, h = d["box"]
        dx = max(x - cx, 0.0, cx - (x + w))
        dy = max(y - cy, 0.0, cy - (y + h))
        db = math.hypot(dx, dy)
        if best is None or dh < best[1]:
            best = (d, dh, db)
    return best


def _shot_result(s: dict) -> tuple[str, tuple[int, int, int]]:
    if s["headshot"]:
        return "헤드샷", COL_HEADSHOT
    if s["hit"]:
        return "명중", COL_HIT
    return "빗나감", COL_MISS


def render_scene(
    rec: Recording,
    scene: Scene,
    motion: MotionResult,
    events: Events,
    enemies: Optional[EnemyTrack],
    out_path: Path,
    lag: float = 0.06,
) -> Path:
    from PIL import Image, ImageDraw

    main = rec.main_rect
    cam = rec.camera()
    cx, cy = cam.cx, cam.cy
    focal = rec.layout.focal_px
    W, H = main.w, main.h
    f_big, f_mid, f_small = _font(22), _font(17), _font(14)
    shots = [s for s in events.shots if scene.start <= s["t"] <= scene.end]
    eps = 1e-6
    spray = [s for s in shots if scene.first_shot - eps <= s["t"] <= scene.last_shot + eps]  # the scene's own shots
    t_new = motion.t[motion.new]
    speed_all = np.hypot(*motion.angular_velocity()[1:])
    dur = scene.end - scene.start

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out_path), "w", options={"movflags": "+faststart"}) as out:
        st = out.add_stream("libx264", rate=60)
        st.width, st.height, st.pix_fmt = W - W % 2, H - H % 2, "yuv420p"
        st.options = {"crf": "20", "preset": "veryfast"}
        for fr in iter_frames(rec.video, start_s=scene.start, color_rects=[main]):
            if fr.t > scene.end:
                break
            img = Image.fromarray(cv2.cvtColor(fr.crops[0], cv2.COLOR_BGR2RGB))
            dr = ImageDraw.Draw(img, "RGBA")
            rel = fr.t - scene.start

            # enemies + nearest-target distances
            dets = enemies.at(fr.t) if enemies is not None else []
            near = _nearest_enemy(dets, cx, cy)
            for d in dets:
                if d.get("marker_only") or d.get("conf", 1.0) < 0.3:
                    continue
                x, y, w, h = d["box"]
                is_near = near is not None and d is near[0]
                dr.rectangle([x, y, x + w, y + h], outline=COL_BODY + ((230,) if is_near else (110,)), width=2 if is_near else 1)
                hx, hy = d["head"]
                r = 6 if is_near else 4
                dr.ellipse([hx - r, hy - r, hx + r, hy + r], outline=COL_HEAD + ((255,) if is_near else (140,)), width=2)
            head_txt, body_txt = "적 없음", ""
            if near is not None:
                d, dh, db = near
                hx, hy = d["head"]
                dr.line([cx, cy, hx, hy], fill=COL_HEAD + (200,), width=2)
                head_txt = f"머리까지 {_deg(dh, focal):.1f}°"
                body_txt = "몸 위" if db == 0 else f"몸까지 {_deg(db, focal):.1f}°"
                dr.text(((cx + hx) / 2 + 8, (cy + hy) / 2 - 10), f"{_deg(dh, focal):.1f}°", font=f_small, fill=COL_HEAD + (255,))

            # shot results near the crosshair (shown when the hit was confirmed, ~150 ms)
            for s in shots:
                show_t = s["hit_t"] if s.get("hit_t") else s["t"] + lag
                if 0 <= fr.t - show_t <= 0.15:
                    txt, col = _shot_result(s)
                    dr.text((cx + 26, cy + 18), txt, font=f_mid, fill=col + (255,))

            # info panel (top left)
            fired = [s for s in spray if s["t"] <= fr.t]
            hits = sum(1 for s in fired if s["hit"] and (s.get("hit_t") or s["t"]) <= fr.t + 1e-6)
            heads = sum(1 for s in fired if s["headshot"] and (s.get("hit_t") or s["t"]) <= fr.t + 1e-6)
            k = int(np.searchsorted(t_new, fr.t + 1e-6)) - 1
            spd = float(np.median(speed_all[max(0, k - 2): k + 1])) if k >= 0 else 0.0
            dr.rounded_rectangle([12, 12, 300, 132], radius=10, fill=COL_PANEL + (175,))
            dr.text((24, 18), f"{scene.label} · {SLOW}배 느리게", font=f_mid, fill=(233, 236, 242, 255))
            dr.text((24, 44), f"사격 {len(fired)}/{scene.shots}  명중 {hits}  헤드 {heads}", font=f_big, fill=(233, 236, 242, 255))
            dr.text((24, 76), f"{head_txt}" + (f"  ·  {body_txt}" if body_txt else ""), font=f_mid, fill=COL_HEAD + (255,))
            dr.text((24, 102), f"조준 속도 {spd:,.0f}°/s   {rel:4.2f}s", font=f_small, fill=(170, 176, 190, 255))

            # timeline (bottom): shot ticks coloured by result, playhead
            x0, x1, yb = 16, W - 16, H - 22
            dr.rounded_rectangle([x0 - 6, yb - 14, x1 + 6, yb + 12], radius=8, fill=COL_PANEL + (160,))
            dr.line([x0, yb, x1, yb], fill=(90, 96, 110, 255), width=2)
            for s in shots:
                xs = x0 + (x1 - x0) * (s["t"] - scene.start) / dur
                _, col = _shot_result(s)
                own = s in spray  # neighbouring sprays inside the margin: faint, not counted
                dr.line([xs, yb - 8, xs, yb + 8], fill=col + ((255,) if own else (70,)), width=3 if own else 2)
            xp = x0 + (x1 - x0) * rel / dur
            dr.polygon([(xp - 6, yb - 12), (xp + 6, yb - 12), (xp, yb - 3)], fill=(255, 255, 255, 255))

            frame = av.VideoFrame.from_ndarray(np.asarray(img)[: st.height, : st.width], format="rgb24")
            for pkt in st.encode(frame):
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)
    return out_path


def make_highlights(
    rec: Recording,
    motion: MotionResult,
    events: Events,
    enemies: Optional[EnemyTrack],
    progress: Callable[[float, str], None] = lambda f, m: None,
    key=None,
) -> list[Scene]:
    """key: what the clips were made from; stored so unchanged results don't re-render them."""
    scenes = pick_scenes(events, rec.duration_s or float(motion.t[-1]))
    lag = events.info.get("typical_hit_lag_s") or 0.06
    for i, sc in enumerate(scenes):
        progress(i / max(1, len(scenes)), f"다시보기 영상 만드는 중… {i + 1}/{len(scenes)}")
        path = rec.analysis_dir / f"highlight_{sc.kind}.mp4"
        render_scene(rec, sc, motion, events, enemies, path, lag=lag)
        sc.file = path.name
    (rec.analysis_dir / "highlights.json").write_text(
        json.dumps({"slow": SLOW, "key": key, "scenes": [asdict(s) | {"label": s.label} for s in scenes]}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    progress(1.0, "다시보기 완료")
    return scenes


def highlights_current(analysis_dir: Path, key) -> bool:
    """True when the clips on disk were made from exactly these results."""
    p = analysis_dir / "highlights.json"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return d.get("key") == key and all((analysis_dir / sc.get("file", "")).is_file() for sc in d.get("scenes", []))


def load_highlights(analysis_dir: Path) -> list[dict]:
    p = analysis_dir / "highlights.json"
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("scenes", [])
    except (OSError, ValueError):
        return []
