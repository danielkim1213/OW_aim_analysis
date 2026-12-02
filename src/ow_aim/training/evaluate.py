"""Score a detector on reviewed frames that were never used for training (the held-out share).

body: a found box counts when it overlaps a checked body box by IoU >= 0.5.
head: a found head counts when its centre lies inside the checked head box (grown by 25 %).
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from ow_aim.training.dataset import DONE, Box, Dataset, Item

Predict = Callable[[np.ndarray], list[Box]]


def iou(a: list[float], b: list[float]) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def _head_hit(pred: list[float], gt: list[float], grow: float = 0.25) -> bool:
    cx, cy = pred[0] + pred[2] / 2, pred[1] + pred[3] / 2
    gx, gy, gw, gh = gt
    return gx - grow * gw <= cx <= gx + (1 + grow) * gw and gy - grow * gh <= cy <= gy + (1 + grow) * gh


def match(pred: list[Box], gt: list[Box], cls: str) -> tuple[int, int, int, list[float]]:
    """(found, wrong, missed, centre errors in px of the found ones)."""
    p = sorted([b for b in pred if b.cls == cls], key=lambda b: -(b.conf or 0))
    g = [b for b in gt if b.cls == cls]
    used: set[int] = set()
    tp, errs = 0, []
    for b in p:
        best, best_v = None, 0.0
        for i, t in enumerate(g):
            if i in used:
                continue
            if cls == "head":
                ok = _head_hit(b.box, t.box)
                v = 1.0 / (1.0 + math.hypot(b.box[0] + b.box[2] / 2 - t.box[0] - t.box[2] / 2,
                                            b.box[1] + b.box[3] / 2 - t.box[1] - t.box[3] / 2)) if ok else 0.0
            else:
                v = iou(b.box, t.box)
                ok = v >= 0.5
            if ok and v > best_v:
                best, best_v = i, v
        if best is not None:
            used.add(best)
            tp += 1
            t = g[best]
            errs.append(math.hypot(b.box[0] + b.box[2] / 2 - t.box[0] - t.box[2] / 2,
                                   b.box[1] + b.box[3] / 2 - t.box[1] - t.box[3] / 2))
    return tp, len(p) - tp, len(g) - tp, errs


def evaluate(ds: Dataset, predict: Predict, items: Optional[list[Item]] = None) -> dict:
    import cv2

    items = items if items is not None else [i for i in ds.items() if i.status == DONE and i.is_val]
    tot = {c: [0, 0, 0] for c in ("body", "head")}
    head_err_deg = []
    false_frames = 0  # frames with something found where nothing should be
    empty_frames = 0
    for it in items:
        img = cv2.imread(str(ds.image_path(it.id)))
        if img is None:
            continue
        pred = predict(img)
        for c in tot:
            tp, fp, fn, errs = match(pred, it.boxes, c)
            tot[c][0] += tp
            tot[c][1] += fp
            tot[c][2] += fn
            if c == "head" and it.focal:
                head_err_deg += [math.degrees(math.atan(e / it.focal)) for e in errs]
        if not it.boxes:
            empty_frames += 1
            false_frames += 1 if pred else 0
    out = {"frames": len(items)}
    for c, (tp, fp, fn) in tot.items():
        out[c] = {
            "found": tp, "wrong": fp, "missed": fn,
            "recall": tp / (tp + fn) if tp + fn else None,  # share of real ones that were found
            "precision": tp / (tp + fp) if tp + fp else None,  # share of found ones that were real
        }
    out["head_error_median_deg"] = float(np.median(head_err_deg)) if head_err_deg else None
    out["empty_frames"] = empty_frames
    out["false_on_empty"] = false_frames / empty_frames if empty_frames else None
    return out


def outline_predict(img: np.ndarray) -> list[Box]:
    from ow_aim.training.sample import outline_drafts

    return outline_drafts(img, None)


def model_predict(model) -> Predict:
    def f(img: np.ndarray) -> list[Box]:
        return [Box(c, b, "model", s) for c, b, s in model.boxes(img)]

    return f


# --------------------------------------------------------------------------- hit shots
def anchor_items(ds: Dataset, items: Optional[list[Item]] = None) -> list[Item]:
    """Frames with a hit shot that the model never trained on (not reviewed, or held out)."""
    items = items if items is not None else ds.items()
    return [i for i in items if i.anchors and (i.status != DONE or i.is_val)]


def anchor_eval(ds: Dataset, predict: Callable[[np.ndarray, Item], list[Box]], items: list[Item],
                head_deg: float = 1.0, margin_px: float = 4.0) -> dict:
    """At the moment of a hit, the crosshair should be on a found body (white X) or within
    head_deg of a found head (red X). Many more samples than the reviewed frames, no labels needed."""
    import cv2

    body, head, errs = [], [], []
    for it in items:
        img = cv2.imread(str(ds.image_path(it.id)))
        if img is None:
            continue
        pred = predict(img, it)
        focal = it.focal or 760.0
        for a in it.anchors:
            x, y = a["x"], a["y"]
            if a["kind"] == "body":
                body.append(any(b.cls == "body" and b.box[0] - margin_px <= x <= b.box[0] + b.box[2] + margin_px
                                and b.box[1] - margin_px <= y <= b.box[1] + b.box[3] + margin_px for b in pred))
            else:
                ds_px = [math.hypot(b.box[0] + b.box[2] / 2 - x, b.box[1] + b.box[3] / 2 - y) for b in pred if b.cls == "head"]
                if ds_px:
                    e = math.degrees(math.atan(min(ds_px) / focal))
                    errs.append(e)
                    head.append(e <= head_deg)
                else:
                    head.append(False)
    out = {
        "body_n": len(body), "body_inside": float(np.mean(body)) if body else None,
        "head_n": len(head), "head_near": float(np.mean(head)) if head else None,
        "head_error_median_deg": float(np.median(errs)) if errs else None,
    }
    parts = [v for v in (out["body_inside"], out["head_near"]) if v is not None]
    out["score"] = float(np.mean(parts)) if parts else None
    return out


def outline_by_video():
    """Outline method on stored frames, with each recording's own mask of static red (weapon decals)."""
    from ow_aim.analysis.enemies import DetectParams, OutlineColor, red_static_mask
    from ow_aim.analysis.recording import load_recording
    from ow_aim.training.sample import outline_drafts

    masks: dict[str, Optional[np.ndarray]] = {}

    def f(img: np.ndarray, it: Item) -> list[Box]:
        if it.video not in masks:
            try:
                rec = load_recording(it.video)
                masks[it.video] = red_static_mask(rec.video, rec.main_rect, OutlineColor(), DetectParams().scale)
            except Exception:  # noqa: BLE001 - recording moved/deleted: score without the mask
                masks[it.video] = None
        return outline_drafts(img, masks[it.video])

    return f


def model_by_item(model) -> Callable[[np.ndarray, Item], list[Box]]:
    def f(img: np.ndarray, _it: Item) -> list[Box]:
        return [Box(c, b, "model", s) for c, b, s in model.boxes(img)]

    return f


def f1(e: dict) -> float:
    """Mean of body and head F1 (found and real at once) of an evaluate() result."""
    vals = []
    for c in ("body", "head"):
        r, p = (e.get(c) or {}).get("recall"), (e.get(c) or {}).get("precision")
        vals.append(2 * r * p / (r + p) if r and p else 0.0)
    return float(np.mean(vals))


def model_score(anchor: dict, ev: dict) -> float:
    """One number for comparing two models on the same frames: hit-shot agreement (when there
    are enough hit shots) and held-out boxes, averaged."""
    parts = [f1(ev)]
    if anchor.get("score") is not None and anchor.get("body_n", 0) + anchor.get("head_n", 0) >= 20:
        parts.append(float(anchor["score"]))
    return float(np.mean(parts))


def should_use(info: dict) -> bool:
    """Use the model for the analysis when it does at least as well as the outline method at the
    hit shots (enough of them), else on the reviewed held-out frames."""
    a = info.get("anchor_eval") or {}
    m, o = (a.get("model") or {}), (a.get("outline") or {})
    if m.get("score") is not None and o.get("score") is not None and (m.get("body_n", 0) + m.get("head_n", 0)) >= 20:
        return m["score"] >= o["score"]
    ev = info.get("eval") or {}
    return f1(ev.get("model") or {}) >= f1(ev.get("outline") or {})
