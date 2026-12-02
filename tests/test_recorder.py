import json
import shutil
import time
from fractions import Fraction
from pathlib import Path

import pytest

from fake_obs import FakeLauncher, FakeObs
from ow_aim.core import recorder as recorder_mod
from ow_aim.core.config import Config, project_root
from ow_aim.core.display import Monitor
from ow_aim.core.layout import Rect
from ow_aim.core.meta import read_meta
from ow_aim.core.obs_setup import NeedsAction
from ow_aim.core.recorder import Phase, RecorderService

MONITOR = Monitor("\\\\.\\DISPLAY2", "Odyssey G40B", 1920, 1080, 0, 0, 240000, 1001)


def wait_until(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def env(tmp_path):
    default = tmp_path / "default.yaml"
    shutil.copy(project_root() / "config" / "default.yaml", default)
    cfg = Config(default, tmp_path / "local.yaml")
    cfg.set("record.directory", str(tmp_path / "videos"))
    obs = FakeObs()
    obs.output_path = str(tmp_path / "videos" / "OW_test.mkv")
    launcher = FakeLauncher(tmp_path / "profiles")
    states, notices = [], []
    svc = RecorderService(
        cfg,
        on_state=states.append,
        on_notice=lambda k, d: notices.append((k, d)),
        client_factory=obs.factory,
        launcher=launcher,
        monitors=lambda: [MONITOR],
        port_probe=lambda h, p: True,
    )
    svc.start()
    yield cfg, obs, launcher, svc, states, notices, tmp_path
    svc.shutdown()


def test_needs_ammo_first(env):
    cfg, obs, launcher, svc, states, notices, _ = env
    with pytest.raises(NeedsAction) as ei:
        svc.toggle().result(5)
    assert ei.value.code == "ammo"
    assert svc.state.phase == Phase.NEEDS_ACTION and svc.state.action == "ammo"


def test_one_button_record_writes_meta(env):
    cfg, obs, launcher, svc, states, notices, tmp = env
    cfg.set_ammo((1920, 1080), Rect(1640, 930, 120, 60))

    svc.toggle().result(5)
    assert wait_until(lambda: svc.state.phase == Phase.RECORDING)
    # OBS configured for the composite frame at the monitor's exact refresh rate
    assert obs.current_profile == "OW_aim_analysis" and obs.current_scene == "OW_aim_analysis"
    assert (obs.video["baseWidth"], obs.video["baseHeight"]) == (1000, 700)
    assert Fraction(obs.video["fpsNumerator"], obs.video["fpsDenominator"]) == Fraction(240000, 1001)
    items = obs.items["OW_aim_analysis"]
    assert len(items) == 2
    main, ammo = sorted(items, key=lambda i: i["sceneItemId"])
    assert main["transform"]["cropLeft"] == 460 and main["transform"]["positionY"] == 0
    assert ammo["transform"]["cropLeft"] == 1640 and ammo["transform"]["positionX"] == 880
    assert ammo["transform"]["positionY"] == 640
    enc = json.loads((tmp / "profiles" / "OW_aim_analysis" / "recordEncoder.json").read_text())
    assert enc == {"rate_control": "CQP", "cqp": 24, "preset2": "p5"}
    assert obs.profile_params[("OW_aim_analysis", "AdvOut", "RecEncoder")] == "obs_nvenc_hevc_tex"
    assert ("record_started", {"partial": False, "foreign": False}) in notices

    obs.advance_frames(2400, render_skipped=12, output_skipped=0)
    svc.toggle().result(5)
    assert wait_until(lambda: any(k == "record_stopped" for k, _ in notices))
    assert wait_until(lambda: svc.state.phase == Phase.READY)
    meta = read_meta(obs.output_path)
    assert meta is not None
    assert meta["original_resolution"] == [1920, 1080]
    assert meta["layout"]["regions"]["ammo"]["frame_rect"] == [880, 640, 120, 60]
    assert meta["obs_stats"]["render_lagged"] == 12 and meta["obs_stats"]["render_total"] == 2400
    assert meta["fps"]["numerator"] == 240000 and meta["warnings"] == []


def test_second_start_does_not_reapply(env):
    cfg, obs, launcher, svc, states, notices, _ = env
    cfg.set_ammo((1920, 1080), Rect(1640, 930, 120, 60))
    svc.toggle().result(5)
    assert wait_until(lambda: svc.state.phase == Phase.RECORDING)
    svc.toggle().result(5)
    assert wait_until(lambda: svc.state.phase == Phase.READY and svc.state.recording_started is None)
    n = obs.calls.count("SetVideoSettings")
    svc.toggle().result(5)
    assert wait_until(lambda: svc.state.phase == Phase.RECORDING)
    assert obs.calls.count("SetVideoSettings") == n


def test_game_resolution_differs_from_monitor(env):
    cfg, obs, launcher, svc, states, notices, _ = env
    cfg.set_ammo((1920, 1080), Rect(1640, 930, 120, 60))
    svc.apply_setup().result(5)
    obs.game_size = (2560, 1440)
    with pytest.raises(NeedsAction) as ei:
        svc.toggle().result(5)
    assert ei.value.code == "ammo" and "2560" in ei.value.message


def test_recording_started_from_obs_gets_meta(env):
    cfg, obs, launcher, svc, states, notices, _ = env
    cfg.set_ammo((1920, 1080), Rect(1640, 930, 120, 60))
    svc.apply_setup().result(5)
    obs._start_later()
    assert wait_until(lambda: svc.state.phase == Phase.RECORDING)
    obs._stop_later()
    assert wait_until(lambda: read_meta(obs.output_path) is not None)


def test_launches_obs_when_closed(env):
    cfg, obs, launcher, svc, states, notices, _ = env
    launcher.running = False
    cfg.set_ammo((1920, 1080), Rect(1640, 930, 120, 60))
    svc.toggle().result(10)
    assert launcher.launched == 1
    assert wait_until(lambda: svc.state.phase == Phase.RECORDING)


def test_start_failure_reports_encoder_problem(env, monkeypatch):
    cfg, obs, launcher, svc, states, notices, _ = env
    monkeypatch.setattr(recorder_mod, "START_TIMEOUT_S", 0.3)
    cfg.set_ammo((1920, 1080), Rect(1640, 930, 120, 60))
    obs.fail_start = True
    svc.toggle().result(5)
    assert wait_until(lambda: svc.state.action == "start_failed", timeout=4)


def test_connect_succeeds_before_ammo_is_set(env):
    cfg, obs, launcher, svc, states, notices, _ = env
    info = svc.connect(launch=True).result(5)
    assert info.get("obsVersion") == "33.0.3"
    assert svc.state.action == "ammo"
