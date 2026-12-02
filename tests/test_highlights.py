import json

from ow_aim.analysis.events import Events
from ow_aim.analysis.highlights import pick_scenes


def _shot(t, hit=False, head=False):
    return {"t": t, "ammo_before": 30, "ammo_after": 29, "hit": hit, "headshot": head, "hit_t": t + 0.06 if hit else None}


def test_pick_best_mid_worst():
    shots = []
    # spray A (10 s): 6/6 hits, 3 heads -> best;  B (20 s): 3/6 -> mid;  C (30 s): 0/6 -> worst;  D: 2-shot tap (ignored)
    shots += [_shot(10 + 0.11 * i, True, i < 3) for i in range(6)]
    shots += [_shot(20 + 0.11 * i, i % 2 == 0) for i in range(6)]
    shots += [_shot(30 + 0.11 * i) for i in range(6)]
    shots += [_shot(40.0, True), _shot(40.11, True)]
    ev = Events(shots=shots, reloads=[], hits=[], dead=[], ammo_track={"t": [], "value": []}, info={})
    sc = {s.kind: s for s in pick_scenes(ev, 60.0)}
    assert sc["best"].first_shot == 10.0 and sc["best"].hits == 6 and sc["best"].headshots == 3
    assert sc["mid"].first_shot == 20.0
    assert sc["worst"].first_shot == 30.0 and sc["worst"].hits == 0
    assert sc["best"].start == 10.0 - 1.5  # starts before the first shot to show the flick


def test_replay_panel_lists_scenes(qtbot, tmp_path):
    from ow_aim.gui.replay import ReplayPanel

    (tmp_path / "highlight_best.mp4").write_bytes(b"x")
    (tmp_path / "highlights.json").write_text(json.dumps({"scenes": [
        {"kind": "best", "label": "가장 잘 쏜 장면", "shots": 5, "hits": 5, "headshots": 4, "file": "highlight_best.mp4"},
        {"kind": "worst", "label": "가장 못 쏜 장면", "shots": 5, "hits": 0, "headshots": 0, "file": "missing.mp4"},
    ]}, ensure_ascii=False), encoding="utf-8")
    w = ReplayPanel()
    qtbot.addWidget(w)
    assert w.load(tmp_path)
    assert len(w.scenes) == 1  # scenes whose clip file is missing are skipped
    assert "명중 5" in w.group.button(0).text()
