import cv2
import numpy as np

from ow_aim.analysis.enemies import DetectParams, OutlineColor, detect

RED = (40, 30, 235)  # BGR, Overwatch-like enemy outline red


def _bg(seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(60, 150, (640, 1000, 3), dtype=np.uint8), (15, 15), 0)
    img[:, :, 2] = np.minimum(img[:, :, 2], 140)  # no red in the background
    return img


def test_outline_with_health_bar_is_confident_enemy():
    img = _bg()
    cv2.ellipse(img, (500, 330), (28, 70), 0, 0, 360, RED, 3)  # body outline
    for k in range(8):  # segmented health bar above the head
        cv2.rectangle(img, (466 + 9 * k, 244), (472 + 9 * k, 249), RED, -1)
    dets = detect(img, OutlineColor(), DetectParams(), None)
    body = [d for d in dets if not d["marker_only"]]
    assert len(body) == 1
    d = body[0]
    x, y, w, h = d["box"]
    assert x <= 500 <= x + w and y <= 330 <= y + h
    assert d["conf"] == 1.0 and d["bar"]
    assert abs(d["head"][0] - 500) < 12 and d["head"][1] < 300  # head at the top of the outline


def test_outline_without_bar_and_filled_sign():
    img = _bg(1)
    cv2.ellipse(img, (300, 330), (25, 60), 0, 0, 360, RED, 3)  # enemy outline, no bar
    cv2.rectangle(img, (700, 200), (780, 260), RED, -1)  # solid red sign
    cv2.line(img, (100, 500), (420, 560), RED, 4)  # tracer streak
    dets = detect(img, OutlineColor(), DetectParams(), None)
    centers = [(d["box"][0] + d["box"][2] / 2, d["conf"]) for d in dets]
    assert any(abs(cx - 300) < 20 and conf >= 0.7 for cx, conf in centers)
    assert not any(700 <= cx <= 780 for cx, _ in centers)  # filled sign rejected
    assert not any(150 <= cx <= 380 and conf > 0 for cx, conf in centers if abs(cx - 300) > 40)  # streak rejected


def test_static_mask_removes_weapon_decal():
    img = _bg(2)
    cv2.ellipse(img, (850, 560), (30, 40), 0, 0, 360, RED, 3)
    static = np.full((320, 500), 255, np.uint8)
    static[260:, 390:] = 0
    assert detect(img, OutlineColor(), DetectParams(), static) == []
