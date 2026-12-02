from ow_aim.analysis.windows import merge_spans, split_spans, windows_from_segments


def seg(t, value, n=10):
    return {"t": t, "n": n, "value": value, "conf": 0.9, "blank": False}


def test_windows_cover_shots_with_margins():
    # idle at 30 until 20 s, three shots at 20.0/20.11/20.22, idle, a reload, then one tap at 60 s
    segs = [seg(0.0, 30, 2000), seg(20.0, 29), seg(20.11, 28), seg(20.22, 27, 3000), seg(45.0, 30, 1500), seg(60.0, 29, 400)]
    spans, shots = windows_from_segments(segs, 30, 100.0)
    assert shots == 4
    assert spans == [(18.5, 20.72), (58.5, 60.5)]


def test_unreadable_stretch_is_covered_entirely():
    # 30 shown, then unreadable from 10 s to 14 s, then 25: the 5 shots happened somewhere in between
    segs = [seg(0.0, 30, 1000), seg(10.0, None, 3), seg(11.0, None, 3), seg(14.0, 25, 100)]
    spans, shots = windows_from_segments(segs, 30, 100.0)
    assert shots == 5
    assert spans[0][0] <= 10.0 - 1.5 + 1e-9 and spans[0][1] >= 14.0


def test_merge_and_split():
    assert merge_spans([(0, 1), (1.2, 2), (5, 6)]) == [(0.0, 2.0), (5.0, 6.0)]
    pieces = split_spans([(0.0, 70.0)], 30.0)
    assert len(pieces) == 3 and pieces[0][0] == 0.0 and pieces[-1][1] == 70.0
