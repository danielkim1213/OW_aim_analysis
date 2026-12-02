"""The one-decode combined pass must give exactly what the three separate passes give."""
import numpy as np

from ow_aim.analysis import synth
from ow_aim.analysis.combined import analyze_combined
from ow_aim.analysis.enemies import detect_enemies
from ow_aim.analysis.events import collect_hud_signals
from ow_aim.analysis.pipeline import analyze_motion
from ow_aim.analysis.recording import load_recording
from test_motion import _write_synthetic_recording


def test_combined_equals_separate_passes(tmp_path):
    video, _ = _write_synthetic_recording(tmp_path, synth.make_world(2048, 1024), seconds=1.2)
    rec = load_recording(video)
    spans = [(0.1, 0.6), (0.8, 1.15)]  # two firing windows, the second split into pieces too
    kw = dict(workers=2, chunk_s=0.3)

    m_sep = analyze_motion(rec, spans=spans, **kw)
    sig_sep, geo = collect_hud_signals(rec, spans=spans, **kw)
    en_sep = detect_enemies(rec, m_sep.t[m_sep.new], spans=spans, **kw)

    m, sig, en = analyze_combined(rec, spans, geo, **kw)

    assert np.array_equal(m.t, m_sep.t) and np.array_equal(m.new, m_sep.new)
    assert np.allclose(m.yaw_step, m_sep.yaw_step) and np.allclose(m.pitch_step, m_sep.pitch_step)
    assert np.array_equal(sig.t, sig_sep.t)
    assert np.allclose(sig.hm_white, sig_sep.hm_white) and np.allclose(sig.hm_red, sig_sep.hm_red)
    assert [s["t"] for s in sig.segments] == [s["t"] for s in sig_sep.segments]
    assert en.t == en_sep.t and en.det == en_sep.det
    assert m.info["spans"] == sig.info["spans"] == en.info["spans"] == [list(x) for x in spans]
