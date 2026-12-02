"""Run the trained enemy detector (ONNX, CPU) and turn its boxes into enemies (body + head).

The analysis only needs onnxruntime, which the app already uses for the ammo counter; the
training tools (torch, ultralytics) are needed only to train.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

CLASSES = ("body", "head")
DEFAULT_CONF = 0.3


def models_dir() -> Path:
    from ow_aim.training.dataset import data_root

    d = data_root().parent / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def model_path() -> Optional[Path]:
    p = models_dir() / "enemy.onnx"
    return p if p.exists() else None


def model_info() -> dict:
    p = models_dir() / "enemy.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def model_id() -> Optional[str]:
    """Changes whenever a new model is installed (used to refresh cached enemy results)."""
    p = model_path()
    if p is None:
        return None
    info = model_info()
    return f"model:{info.get('created', '')}:{p.stat().st_size}"


class EnemyModel:
    def __init__(self, path: Optional[Path] = None, threads: int = 1, conf: float = DEFAULT_CONF):
        import onnxruntime as ort

        path = Path(path) if path else model_path()
        if path is None:
            raise FileNotFoundError("enemy model not trained yet")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        oshape = self.sess.get_outputs()[0].shape
        # (1, 4 + classes, candidates) needs NMS; (1, N, 6) end-to-end output is final. With two classes
        # both have a 6 in them, so look at the middle axis.
        self.layout = "classic" if oshape[1] == 4 + len(CLASSES) else "e2e"
        _, _, self.in_h, self.in_w = [int(x) for x in inp.shape]
        self.conf = conf

    # ---- raw boxes -----------------------------------------------------------
    def boxes(self, bgr: np.ndarray, conf: Optional[float] = None) -> list[tuple[str, list[float], float]]:
        """[(class, [x, y, w, h], score)] in image pixels."""
        conf = self.conf if conf is None else conf
        h0, w0 = bgr.shape[:2]
        r = min(self.in_w / w0, self.in_h / h0)
        nw, nh = int(round(w0 * r)), int(round(h0 * r))
        px, py = (self.in_w - nw) / 2, (self.in_h - nh) / 2
        left, top = int(round(px - 0.1)), int(round(py - 0.1))
        canvas = np.full((self.in_h, self.in_w, 3), 114, np.uint8)
        canvas[top : top + nh, left : left + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.input_name: np.ascontiguousarray(x)})[0][0]
        res = []
        if self.layout == "e2e":  # end-to-end head: (N, x1 y1 x2 y2 score cls), no NMS needed
            for x1, y1, x2, y2, s, c in out:
                if s < conf:
                    continue
                res.append((int(c), float(x1), float(y1), float(x2), float(y2), float(s)))
        else:  # classic head: (4 + classes, N) -> per-class NMS
            pred = out.T
            scores = pred[:, 4:]
            cls = scores.argmax(1)
            sc = scores.max(1)
            keep = sc >= conf
            pred, cls, sc = pred[keep], cls[keep], sc[keep]
            for c in np.unique(cls):
                m = cls == c
                b = pred[m, :4]
                rects = [[float(cx - w / 2), float(cy - h / 2), float(w), float(h)] for cx, cy, w, h in b]
                idx = cv2.dnn.NMSBoxes(rects, sc[m].tolist(), conf, 0.5)
                for i in np.array(idx).reshape(-1):
                    x1, y1, w, h = rects[i]
                    res.append((int(c), x1, y1, x1 + w, y1 + h, float(sc[m][i])))
        out_boxes = []
        for c, x1, y1, x2, y2, s in res:
            if not 0 <= c < len(CLASSES):
                continue
            x1, x2 = (x1 - left) / r, (x2 - left) / r
            y1, y2 = (y1 - top) / r, (y2 - top) / r
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w0), x2), min(float(h0), y2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            out_boxes.append((CLASSES[c], [x1, y1, x2 - x1, y2 - y1], s))
        return out_boxes

    # ---- enemies (same format as the outline method) -------------------------
    def detect(self, bgr: np.ndarray) -> list[dict]:
        return assemble_enemies(self.boxes(bgr))


def assemble_enemies(boxes: list[tuple[str, list[float], float]]) -> list[dict]:
    """Pair every head with the body it sits on; bodies without a visible head get an estimate."""
    bodies = sorted([b for b in boxes if b[0] == "body"], key=lambda b: -b[2])
    heads = [b for b in boxes if b[0] == "head"]
    used: set[int] = set()
    dets = []
    for _, (x, y, w, h), s in bodies:
        best, best_key = None, None
        for i, (_, (hx, hy, hw, hh), hs) in enumerate(heads):
            if i in used:
                continue
            cx, cy = hx + hw / 2, hy + hh / 2
            if not (x - 0.1 * w <= cx <= x + 1.1 * w and y - 0.15 * h <= cy <= y + 0.55 * h):
                continue
            key = (-hs, abs(cx - (x + w / 2)) / max(w, 1))
            if best_key is None or key < best_key:
                best, best_key = i, key
        det = {"box": [x, y, w, h], "conf": round(s, 3), "px": 0, "bar": False, "marker_only": False}
        if best is not None:
            used.add(best)
            hx, hy, hw, hh = heads[best][1]
            det |= {"head": [hx + hw / 2, hy + hh / 2], "head_box": [hx, hy, hw, hh], "head_conf": round(heads[best][2], 3)}
        else:
            det |= {"head": [x + w / 2, y + 0.12 * h], "head_est": True}
        dets.append(det)
    for i, (_, (hx, hy, hw, hh), hs) in enumerate(heads):
        if i in used:
            continue  # a head without a body (body behind cover)
        dets.append({"box": [hx, hy, hw, hh], "conf": round(hs, 3), "px": 0, "bar": False, "marker_only": False,
                     "head": [hx + hw / 2, hy + hh / 2], "head_box": [hx, hy, hw, hh], "head_conf": round(hs, 3),
                     "head_only": True})
    return dets


def input_size_for(width: int, aspect: float = 1000 / 640) -> tuple[int, int]:
    """(height, width) of the model input for a main region of this aspect, multiples of 32."""
    return int(math.ceil(width / aspect / 32) * 32), int(width)


# --------------------------------------------------------------------------- graphics card
def torch_model_path() -> Optional[Path]:
    p = models_dir() / "enemy.torchscript"
    return p if p.exists() else None


def gpu_ready() -> bool:
    """The trained model can run on the graphics card (training tools installed, NVIDIA card)."""
    import os

    if os.environ.get("OW_AIM_ENEMY_GPU", "1") == "0" or torch_model_path() is None:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - torch missing or broken: the CPU path still works
        return False


class TorchEnemyModel:
    """Same model on the graphics card, many frames at once (~5 ms a frame vs ~110 ms on one CPU core)."""

    def __init__(self, path: Optional[Path] = None, conf: float = DEFAULT_CONF, half: bool = True):
        import torch

        self.torch = torch
        self.dev = torch.device("cuda")
        path = Path(path) if path else torch_model_path()
        self.m = torch.jit.load(str(path), map_location=self.dev).eval()
        self.half = half
        if half:
            self.m = self.m.half()
        self.in_h, self.in_w = model_info().get("input", [640, 960])
        self.conf = conf
        self.batch = 16  # always this many frames per run: a new batch size makes the runtime re-prepare (slow)

    def boxes_batch(self, imgs: list[np.ndarray], conf: Optional[float] = None) -> list[list[tuple[str, list[float], float]]]:
        if len(imgs) > self.batch:
            return [r for i in range(0, len(imgs), self.batch) for r in self.boxes_batch(imgs[i : i + self.batch], conf)]
        n = len(imgs)
        if n < self.batch:
            imgs = list(imgs) + [imgs[-1]] * (self.batch - n)
        return self._run(imgs, conf)[:n]

    def _run(self, imgs: list[np.ndarray], conf: Optional[float]) -> list[list[tuple[str, list[float], float]]]:
        import torch.nn.functional as F
        import torchvision

        torch = self.torch
        conf = self.conf if conf is None else conf
        h0, w0 = imgs[0].shape[:2]
        r = min(self.in_w / w0, self.in_h / h0)
        nw, nh = int(round(w0 * r)), int(round(h0 * r))
        left, top = int(round((self.in_w - nw) / 2 - 0.1)), int(round((self.in_h - nh) / 2 - 0.1))
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(np.stack(imgs))).to(self.dev, non_blocking=True)
            x = x.permute(0, 3, 1, 2).flip(1).float()  # BGR -> RGB, channels first
            x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
            canvas = torch.full((len(imgs), 3, self.in_h, self.in_w), 114.0, device=self.dev)
            canvas[:, :, top : top + nh, left : left + nw] = x
            canvas = canvas / 255.0
            out = self.m(canvas.half() if self.half else canvas)
            out = (out[0] if isinstance(out, (list, tuple)) else out).float()
            B = out.shape[0]
            if out.shape[-1] == 6 and out.shape[1] != 6:  # end-to-end head: (B, N, x1 y1 x2 y2 score cls)
                bi = torch.arange(B, device=self.dev)[:, None].expand(B, out.shape[1]).reshape(-1)
                o = out.reshape(-1, 6)
                xyxy, sc, cls = o[:, :4], o[:, 4], o[:, 5].long()
                keep = sc >= conf
                xyxy, sc, cls, bi = xyxy[keep], sc[keep], cls[keep], bi[keep]
            else:  # (B, 4 + classes, N): every image's candidates at once, one NMS for the batch
                p = out.permute(0, 2, 1)
                sc, cls = p[..., 4:].max(-1)
                keep = sc >= conf
                bi = keep.nonzero()[:, 0]
                p, sc, cls = p[keep], sc[keep], cls[keep]
                xyxy = torch.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2,
                                    p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
                k = torchvision.ops.batched_nms(xyxy, sc, cls + bi * len(CLASSES), 0.5)
                xyxy, sc, cls, bi = xyxy[k], sc[k], cls[k], bi[k]
            rows = torch.cat([xyxy, sc[:, None], cls[:, None].float(), bi[:, None].float()], 1).cpu().numpy()  # one copy back
        res: list[list[tuple[str, list[float], float]]] = [[] for _ in range(len(imgs))]
        for x1, y1, x2, y2, s, c, b in rows:
            c = int(c)
            if not 0 <= c < len(CLASSES):
                continue
            x1, x2 = max(0.0, (x1 - left) / r), min(float(w0), (x2 - left) / r)
            y1, y2 = max(0.0, (y1 - top) / r), min(float(h0), (y2 - top) / r)
            if x2 - x1 >= 1 and y2 - y1 >= 1:
                res[int(b)].append((CLASSES[c], [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], float(s)))
        return res

    def boxes(self, bgr: np.ndarray, conf: Optional[float] = None) -> list[tuple[str, list[float], float]]:
        return self.boxes_batch([bgr], conf)[0]

    def detect_batch(self, imgs: list[np.ndarray]) -> list[list[dict]]:
        return [assemble_enemies(b) for b in self.boxes_batch(imgs)]
