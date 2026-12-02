from fractions import Fraction

import av
import numpy as np
import pytest

from ow_aim.analysis import synth
from ow_aim.analysis.motion import OrientationTracker, RotationEstimator
from ow_aim.analysis.pipeline import MotionResult, analyze_motion
from ow_aim.analysis.preprocess import DuplicateDetector
from ow_aim.analysis.recording import AnalysisError, Camera, load_recording
from ow_aim.core.layout import Rect, compute_layout
from ow_aim.core.meta import build_meta, write_meta

LAYOUT = compute_layout((1920, 1080), Rect(1640, 930, 120, 60))


def _cam(scale=1.0) -> Camera:
    W, H = LAYOUT.original_resolution
    src = LAYOUT.main_source
    return Camera(LAYOUT.focal_px, W / 2 - src.x - 0.5, H / 2 - src.y - 0.5).scaled(scale)


@pytest.fixture(scope="module")
def world():
    return synth.make_world(2048, 1024)


def test_rotation_estimator_tracks_flicks(world):
    cam = _cam(0.5)
    path = synth.aim_path(240, 2.0, "mixed", seed=3)
    est = RotationEstimator(cam)
    tr = OrientationTracker(path.yaw[0], path.pitch[0])
    yaws, steps = [path.yaw[0]], []
    for img, _ in synth.render_sequence(path, cam, (500, 320), world=world):
        st = est.step(img)
        if st is not None:
            steps.append(st)
            yaws.append(tr.apply(st)[0])
    true_step = np.diff(path.yaw)
    est_step = np.array([s.yaw for s in steps])
    assert all(s.ok for s in steps)
    assert np.mean(np.abs(est_step - true_step)) < 0.05
    assert np.max(np.abs(np.array(yaws) - path.yaw)) < 1.0
    # signs: + yaw = right, + pitch = up
    assert np.sign(est_step[np.argmax(np.abs(true_step))]) == np.sign(true_step[np.argmax(np.abs(true_step))])


def test_pitch_sign(world):
    cam = _cam(0.5)
    t = np.arange(60) / 240
    path = synth.Path(t, np.zeros(60), np.linspace(0, 6, 60))  # looking up
    est = RotationEstimator(cam)
    pitch = [st.pitch for img, _ in synth.render_sequence(path, cam, (500, 320), world=world) if (st := est.step(img))]
    assert np.sum(pitch) == pytest.approx(6.0, abs=0.3)


def test_duplicate_detector(world):
    cam = _cam(0.5)
    path = synth.aim_path(240, 0.5, "mixed", seed=1)
    det = DuplicateDetector()
    got, truth = [], []
    for img, is_dup in synth.render_sequence(path, cam, (500, 320), world=world, dup_ratio=0.4, seed=5):
        got.append(det.is_duplicate(img))
        truth.append(is_dup)
    assert got == truth


def _write_synthetic_recording(tmp_path, world, seconds=1.5, dup_ratio=0.3):
    fps = Fraction(240000, 1001)
    path = synth.aim_path(float(fps), seconds, "mixed", seed=7)
    cam = _cam(1.0)
    main = LAYOUT.main_frame
    fw, fh = LAYOUT.frame_size
    video = tmp_path / "OW_synth.mkv"
    with av.open(str(video), "w") as out:
        s = out.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = fw, fh, "yuv420p"
        s.options = {"crf": "16", "preset": "ultrafast", "g": "240"}
        for img, _ in synth.render_sequence(path, cam, (main.w, main.h), world=world, dup_ratio=dup_ratio, seed=2):
            frame = np.zeros((fh, fw), np.uint8)
            frame[main.y : main.y + main.h, main.x : main.x + main.w] = img
            vf = av.VideoFrame.from_ndarray(np.dstack([frame] * 3), format="bgr24")
            for pkt in s.encode(vf):
                out.mux(pkt)
        for pkt in s.encode():
            out.mux(pkt)
    applied = {
        "fps": [fps.numerator, fps.denominator],
        "display_refresh": [fps.numerator, fps.denominator],
        "layout": LAYOUT.to_dict(),
        "capture": {"method": "game_capture"},
        "encoder": {"id": "libx264"},
    }
    meta = build_meta(video, "a", "b", seconds, applied,
                      {"fpsNumerator": fps.numerator, "fpsDenominator": fps.denominator, "outputWidth": fw, "outputHeight": fh},
                      {}, {"drop_ratio": 0.0})
    write_meta(video, meta)
    return video, path


def test_pipeline_end_to_end(tmp_path, world):
    video, path = _write_synthetic_recording(tmp_path, world)
    rec = load_recording(video)
    assert rec.layout.frame_size == LAYOUT.frame_size
    m = analyze_motion(rec, workers=2, chunk_s=0.4)  # several chunks -> exercises the seams
    assert len(m) == len(path.t)
    assert np.all(np.diff(m.t) > 0)
    assert 0.2 < m.info["duplicate_ratio"] < 0.4
    assert m.ok[m.new].mean() > 0.98
    # integrated aim track follows the pose actually shown in each frame (repeats show the previous pose)
    dup = synth.duplicate_mask(len(path.t), 0.3, seed=2)
    shown = np.maximum.accumulate(np.where(dup, 0, np.arange(len(dup))))
    truth = path.yaw[shown]
    assert np.array_equal(~m.new[1:], dup[1:])
    err = np.abs((m.yaw - m.yaw[0]) - (truth - truth[0]))
    assert err.max() < 1.5, err.max()
    m.save(tmp_path / "m.npz")
    m2 = MotionResult.load(tmp_path / "m.npz")
    assert np.array_equal(m2.new, m.new) and m2.info["version"] == m.info["version"]


def test_resolution_mismatch_is_rejected(tmp_path, world):
    video, _ = _write_synthetic_recording(tmp_path, world, seconds=0.1)
    meta_path = video.with_name(video.stem + ".meta.json")
    import json

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["layout"]["frame_size"] = [1280, 720]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(AnalysisError):
        load_recording(video)
