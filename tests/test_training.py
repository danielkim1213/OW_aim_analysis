"""Enemy-detector training data, review screen, model output handling and the agreement check."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ow_aim.analysis.enemies import EnemyTrack
from ow_aim.analysis.enemy_check import Anchor, anchor_check
from ow_aim.analysis.enemy_model import CLASSES, EnemyModel, assemble_enemies, input_size_for
from ow_aim.training.dataset import DONE, SKIP, TODO, Box, Dataset, Item, item_id
from ow_aim.training.evaluate import evaluate, iou, match
from ow_aim.training.sample import choose_times, head_box_from_point


def _item(i, video="C:/v/OW_a.mkv", t=1.0, kind="fire", boxes=(), priority=1.0, status=TODO):
    return Item(id=item_id(video, t + i), video=video, t=t + i, width=200, height=120, kind=kind,
                boxes=list(boxes), draft=list(boxes), priority=priority, status=status, focal=100.0)


def _img(w=200, h=120):
    img = np.full((h, w, 3), 60, np.uint8)
    cv2.rectangle(img, (50, 30), (80, 100), (40, 40, 220), 2)
    return img


def test_dataset_roundtrip_queue_and_split(tmp_path):
    ds = Dataset(tmp_path / "d")
    a = _item(0, boxes=[Box("body", [50, 30, 30, 70]), Box("head", [58, 30, 12, 12])], priority=1.0)
    b = _item(1, kind="hit", priority=3.0)
    c = _item(2, priority=2.0, status=DONE)
    for it in (a, b, c):
        ds.add(it, _img())
    back = ds.load(a.id)
    assert back.boxes[0].cls == "body" and back.boxes[1].box == [58, 30, 12, 12]
    assert [i.id for i in ds.review_queue()] == [b.id, a.id]  # most useful first, reviewed ones left out
    ds.mark(back, SKIP)
    st = ds.stats()
    assert st == st | {"total": 3, "done": 1, "skip": 1, "todo": 1}
    # the held-out share is decided by the id only, so it never changes between trainings
    ids = [item_id("C:/v/OW_b.mkv", t / 10) for t in range(2000)]
    share = np.mean([Item(id=i, video="", t=0, width=1, height=1, kind="fire").is_val for i in ids])
    assert 0.1 < share < 0.2
    assert ds.delete_video("C:/v/OW_a.mkv") == 3 and ds.items() == []


def test_choose_times_spacing_and_kinds():
    anchors = [(10.0, "body"), (10.2, "head"), (10.9, "body"), (30.0, "body")]
    plan = choose_times(anchors, spans=[(9.0, 12.0), (29.0, 31.0)], duration=60.0)
    hits = [t for t, k in plan if k == "hit"]
    assert 10.2 in hits and 10.0 not in hits  # head hits win, 0.5 s apart
    assert all(b - a >= 0.5 for a, b in zip(hits, hits[1:]))
    fire = [t for t, k in plan if k == "fire"]
    assert fire and all(min(abs(t - h) for h in hits) >= 0.3 for t in fire)
    idle = [t for t, k in plan if k == "idle"]
    assert idle and all(not (8.5 <= t <= 12.5 or 28.5 <= t <= 31.5) for t in idle)


def test_head_box_from_point_is_centred_and_bounded():
    x, y, w, h = head_box_from_point(100, 50, 40, 120)
    assert (x + w / 2, y + h / 2) == (100, 50) and w == h == 12
    assert head_box_from_point(0, 0, 2, 4)[2] == 6  # never below 6 px


def test_assemble_pairs_heads_with_bodies():
    boxes = [
        ("body", [100, 100, 40, 120], 0.9),
        ("head", [112, 100, 14, 14], 0.8),  # on that body
        ("head", [300, 50, 10, 10], 0.7),  # body hidden behind cover
        ("body", [400, 100, 40, 100], 0.6),  # head not visible
    ]
    dets = assemble_enemies(boxes)
    assert len(dets) == 3
    a = next(d for d in dets if d["box"][0] == 100)
    assert a["head"] == [119, 107] and a["head_box"] == [112, 100, 14, 14]
    b = next(d for d in dets if d["box"][0] == 400)
    assert b.get("head_est") and b["head"] == [420, 112]
    c = next(d for d in dets if d.get("head_only"))
    assert c["head"] == [305, 55]


def test_onnx_output_is_unletterboxed():
    """Classic (4 + classes, N) output: per-class NMS and back to image pixels."""
    m = EnemyModel.__new__(EnemyModel)
    m.in_h, m.in_w, m.conf, m.input_name, m.layout = 640, 960, 0.3, "images", "classic"
    # image 1000x640 -> scale 0.96 -> 960x614, padded 13 px top
    r, top = 0.96, 13
    def cand(x, y, w, h, body, head):
        return [(x + w / 2) * r, (y + h / 2) * r + top, w * r, h * r, body, head]
    raw = np.array([cand(100, 100, 50, 150, 0.9, 0.0), cand(102, 101, 50, 150, 0.8, 0.0),
                    cand(115, 100, 20, 20, 0.0, 0.7), cand(600, 300, 30, 30, 0.1, 0.2)], np.float32).T[None]
    m.sess = SimpleNamespace(run=lambda _o, _i: [raw])
    out = m.boxes(np.zeros((640, 1000, 3), np.uint8))
    assert sorted(c for c, _, _ in out) == ["body", "head"]  # duplicate body suppressed, weak ones dropped
    body = next(b for c, b, _ in out if c == "body")
    assert np.allclose(body, [100, 100, 50, 150], atol=0.6)


def test_input_size_keeps_aspect_in_multiples_of_32():
    assert input_size_for(960) == (640, 960)
    assert input_size_for(640) == (416, 640)


def test_match_and_evaluate(tmp_path):
    gt = [Box("body", [10, 10, 40, 100]), Box("head", [22, 10, 14, 14]), Box("body", [200, 10, 40, 100])]
    pred = [Box("body", [12, 12, 40, 96], conf=0.9), Box("head", [24, 12, 12, 12], conf=0.8),
            Box("body", [500, 10, 40, 100], conf=0.5)]
    assert iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(1 / 3)
    assert match(pred, gt, "body")[:3] == (1, 1, 1)
    assert match(pred, gt, "head")[:3] == (1, 0, 0)
    ds = Dataset(tmp_path / "d")
    it = _item(0, boxes=gt, status=DONE)
    empty = _item(1, status=DONE)
    for x in (it, empty):
        ds.add(x, _img())
    ev = evaluate(ds, lambda img: pred, [it, empty])
    assert ev["body"]["recall"] == 0.5 and ev["head"]["recall"] == 1.0
    assert ev["head"]["precision"] == 0.5  # the same head "found" on the empty frame is wrong
    assert ev["false_on_empty"] == 1.0  # something was found on a frame without enemies


def test_write_labels_detector_format(tmp_path, monkeypatch):
    monkeypatch.setenv("OW_AIM_ENEMY_DATA", str(tmp_path / "enemy_data"))
    from ow_aim.training.train import auto_epochs, write_labels

    ds = Dataset()
    it = _item(0, boxes=[Box("body", [50, 30, 30, 70]), Box("head", [190, 110, 20, 20])], status=DONE)
    neg = _item(1, status=DONE)
    todo = _item(2, boxes=[Box("body", [1, 1, 5, 5])])
    for x in (it, neg, todo):
        ds.add(x, _img())
    train, val = write_labels(ds)
    assert len(train) + len(val) == 2
    lines = (ds.labels / f"{it.id}.txt").read_text().split("\n")
    c, cx, cy, w, h = map(float, lines[0].split())
    assert c == CLASSES.index("body") and (cx, cy, w, h) == pytest.approx((65 / 200, 65 / 120, 30 / 200, 70 / 120), abs=1e-5)
    c, cx, cy, w, h = map(float, lines[1].split())  # clipped at the image edge
    assert (cx, cy, w, h) == pytest.approx((195 / 200, 115 / 120, 10 / 200, 10 / 120), abs=1e-5)
    assert (ds.labels / f"{neg.id}.txt").read_text() == ""  # a frame with no enemy teaches "nothing here"
    assert not (ds.labels / f"{todo.id}.txt").exists()
    assert auto_epochs(100) == 150 and auto_epochs(500) == 60


def test_enemy_track_nearest_detection():
    tr = EnemyTrack([1.0, 1.0333, 1.0667], [[{"id": 0}], [{"id": 1}], [{"id": 2}]])
    assert tr.at(1.02)[0]["id"] == 1  # nearer to the next one
    assert tr.at(1.01)[0]["id"] == 0
    assert tr.at(0.99)[0]["id"] == 0
    assert tr.at(2.0) == []  # too far from any detection
    assert tr.detector == "outline"


def test_anchor_check_at_shot_moment():
    det = {"box": [90, 50, 20, 60], "head": [100, 55], "conf": 0.9}
    tr = EnemyTrack([1.0, 2.0], [[det], [dict(det, box=[0, 0, 10, 10], head=[5, 5])]])
    res = anchor_check([Anchor(1.0, "body", 5.0), Anchor(1.0, "head", 5.0), Anchor(2.0, "body", 5.0)],
                       tr, center=(100, 60), focal=500.0)
    assert res["body_inside"] == 0.5 and res["head_near"] == 1.0
    assert res["head_error_median_deg"] == pytest.approx(np.degrees(np.arctan(5 / 500)))


def test_highlights_current(tmp_path):
    from ow_aim.analysis.highlights import highlights_current

    (tmp_path / "highlight_best.mp4").write_bytes(b"x")
    (tmp_path / "highlights.json").write_text(json.dumps({"key": [1, 2], "scenes": [{"file": "highlight_best.mp4"}]}))
    assert highlights_current(tmp_path, [1, 2])
    assert not highlights_current(tmp_path, [1, 3])
    (tmp_path / "highlight_best.mp4").unlink()
    assert not highlights_current(tmp_path, [1, 2])


# --------------------------------------------------------------------------- review screen
def test_label_page_review_flow(qtbot, tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    monkeypatch.setenv("OW_AIM_ENEMY_DATA", str(tmp_path / "enemy_data"))
    from ow_aim.gui.label_page import LabelPage

    ds = Dataset()
    first = _item(0, kind="hit", boxes=[Box("body", [50, 30, 30, 70])], priority=3.0)
    first.anchors = [{"kind": "head", "x": 100, "y": 60}]
    second = _item(1, boxes=[Box("body", [10, 10, 20, 20])], priority=1.0)
    for x in (first, second):
        ds.add(x, _img())
    page = LabelPage(SimpleNamespace(window=None, cfg=None, listeners=[]))
    qtbot.addWidget(page)
    page.resize(1100, 700)
    page.show()
    qtbot.waitExposed(page)
    assert page.cur.id == first.id and page.stack.currentIndex() == 1
    cv = page.canvas
    # draw a head box with key 2, then drag on the picture
    QTest.keyClick(cv, Qt.Key_2)
    a, b = cv.to_view(120, 40), cv.to_view(140, 60)
    QTest.mousePress(cv, Qt.LeftButton, Qt.NoModifier, QPoint(int(a.x()), int(a.y())))
    QTest.mouseMove(cv, QPoint(int(b.x()), int(b.y())))
    QTest.mouseRelease(cv, Qt.LeftButton, Qt.NoModifier, QPoint(int(b.x()), int(b.y())))
    assert len(cv.boxes) == 2 and cv.boxes[-1].cls == "head" and cv.boxes[-1].src == "user"
    QTest.keyClick(cv, Qt.Key_Return)
    saved = ds.load(first.id)
    assert saved.status == DONE and [b.cls for b in saved.boxes] == ["body", "head"]
    assert page.cur.id == second.id
    # "no enemy" clears the proposal; back returns to the previous frame
    QTest.keyClick(cv, Qt.Key_N)
    assert ds.load(second.id).status == DONE and ds.load(second.id).boxes == []
    QTest.keyClick(page.canvas, Qt.Key_Left)
    assert page.cur.id == second.id
    QTest.keyClick(page.canvas, Qt.Key_Left)
    assert page.cur.id == first.id
    # select the head box, delete it, start over from the proposal
    hb = cv.to_view(130, 50)
    QTest.mouseClick(cv, Qt.LeftButton, Qt.NoModifier, QPoint(int(hb.x()), int(hb.y())))
    assert cv.sel is not None and cv.boxes[cv.sel].cls == "head"
    QTest.keyClick(cv, Qt.Key_Delete)
    assert [b.cls for b in cv.boxes] == ["body"]
    QTest.keyClick(cv, Qt.Key_Z)  # zoom onto the crosshair (where the shot hit) and back
    assert cv.zoom == 3.0 and (cv.center.x(), cv.center.y()) == (100, 60)
    QTest.keyClick(cv, Qt.Key_Z)
    assert cv.zoom == 1.0
    assert page.train_btn.isEnabled() is False  # fewer than 50 checked frames



def test_anchor_eval_and_model_choice(tmp_path, monkeypatch):
    """Scored at hit shots of frames not trained on; the analysis uses the model only if it does as well."""
    from ow_aim.training.evaluate import anchor_eval, anchor_items, should_use

    ds = Dataset(tmp_path / "d")
    a = _item(0, kind="hit", status=TODO)
    a.anchors = [{"kind": "body", "x": 60, "y": 60}, {"kind": "head", "x": 64, "y": 36}]
    trained = _item(1, kind="hit", status=DONE)
    trained.anchors = [{"kind": "body", "x": 60, "y": 60}]
    for x in (a, trained):
        ds.add(x, _img())
    hits = anchor_items(ds)
    assert [i.id for i in hits] == [a.id] or trained.is_val
    good = lambda img, it: [Box("body", [50, 30, 30, 70]), Box("head", [58, 30, 12, 12])]  # noqa: E731
    bad = lambda img, it: [Box("body", [150, 30, 30, 70])]  # noqa: E731
    g, b = anchor_eval(ds, good, [a]), anchor_eval(ds, bad, [a])
    assert g["body_inside"] == 1.0 and g["head_near"] == 1.0 and b["score"] == 0.0
    enough = lambda s: {"score": s, "body_n": 30, "head_n": 5}  # noqa: E731
    assert should_use({"anchor_eval": {"model": enough(0.6), "outline": enough(0.4)}})
    assert not should_use({"anchor_eval": {"model": enough(0.3), "outline": enough(0.4)}})

    # a model that lost to the outline method is not used by the analysis
    import json as _json

    from ow_aim.analysis.enemies import current_detector
    from ow_aim.analysis.enemy_model import models_dir

    monkeypatch.setenv("OW_AIM_ENEMY_DATA", str(tmp_path / "enemy_data"))
    monkeypatch.delenv("OW_AIM_ENEMY_MODEL", raising=False)
    (models_dir() / "enemy.onnx").write_bytes(b"x")
    (models_dir() / "enemy.json").write_text(_json.dumps({"created": "1", "use": False}), encoding="utf-8")
    assert current_detector() == (None, "outline")
    (models_dir() / "enemy.json").write_text(_json.dumps({"created": "1", "use": True}), encoding="utf-8")
    assert current_detector()[1].startswith("model:")
