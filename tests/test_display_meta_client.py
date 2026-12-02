import base64
import hashlib
import json
import sys
from fractions import Fraction

import pytest

from ow_aim.core import display
from ow_aim.core.meta import StatsSnapshot, build_meta, meta_path_for, read_meta, stats_delta, write_meta
from ow_aim.core.obs_client import auth_response
from ow_aim.core.obs_launcher import read_websocket_config, write_websocket_config


@pytest.mark.parametrize(
    "num, den, expected",
    [
        (56522000, 235744, Fraction(240000, 1001)),  # real Odyssey G40B reading: 239.76008 Hz
        (52819000, 880307, Fraction(60)),  # 60.001 Hz laptop panel
        (144000, 1000, Fraction(144)),
        (165000, 1000, Fraction(165)),
        (59940, 1000, Fraction(60000, 1001)),
    ],
)
def test_normalize_rate(num, den, expected):
    assert display.normalize_rate(num, den) == expected


def test_pick_default_monitor_prefers_high_refresh():
    a = display.Monitor("\\\\.\\DISPLAY1", "laptop", 1920, 1200, 1920, 0, 60, 1)
    b = display.Monitor("\\\\.\\DISPLAY2", "gaming", 1920, 1080, 0, 0, 240000, 1001)
    assert display.pick_default_monitor([a, b]) is b
    assert display.find_monitor([a, b], "\\\\.\\DISPLAY1") is a


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_list_monitors_live():
    mons = display.list_monitors()
    assert mons, "QueryDisplayConfig returned no monitors"
    for m in mons:
        assert m.width > 0 and m.height > 0 and 20 < m.refresh_hz < 1000


def test_stats_delta():
    s = StatsSnapshot(10, 1000, 5, 1000)
    e = StatsSnapshot(30, 3000, 25, 2900)
    d = stats_delta(s, e)
    assert d["render_lagged"] == 20 and d["render_total"] == 2000
    assert d["encode_skipped"] == 20 and d["output_total"] == 1900
    assert d["drop_ratio"] == pytest.approx(20 / 2000 + 20 / 1900, abs=1e-6)


def _applied():
    return {
        "fps": [240000, 1001],
        "display_refresh": [240000, 1001],
        "layout": {
            "original_resolution": [1920, 1080],
            "fov_horizontal": 103.0,
            "focal_px": 763.6,
            "frame_size": [1000, 700],
            "regions": {"main": {"frame_rect": [0, 0, 1000, 640], "source_rect": [460, 220, 1000, 640]}},
        },
        "capture": {"method": "game_capture"},
        "encoder": {"id": "obs_nvenc_hevc_tex", "cqp": 24},
    }


def test_meta_roundtrip(tmp_path):
    video = tmp_path / "OW_2026-11-30.mkv"
    meta = build_meta(
        video, "a", "b", 12.5, _applied(),
        {"fpsNumerator": 240000, "fpsDenominator": 1001, "outputWidth": 1000, "outputHeight": 700},
        {"obsVersion": "33.0.3"}, {"drop_ratio": 0.01},
    )
    assert meta["fps"]["value"] == pytest.approx(239.76, abs=0.01)
    assert meta["warnings"] == []
    path = write_meta(video, meta)
    assert path == meta_path_for(video) == tmp_path / "OW_2026-11-30.meta.json"
    assert read_meta(video)["focal_px"] == 763.6


def test_meta_flags_layout_mismatch(tmp_path):
    meta = build_meta(tmp_path / "x.mkv", "a", "b", 1, _applied(),
                      {"outputWidth": 1920, "outputHeight": 1080}, {}, {}, stats_partial=True)
    assert "layout_mismatch" in meta["warnings"] and "stats_partial" in meta["warnings"]


def test_auth_response_matches_protocol():
    pw, salt, challenge = "supersecretpassword", "lM1GncleQOaCu9lT1yeUZhFYnqhsLLP1G5lAGo3ixaI=", "+IxH4CnCiqpX1rM9scsNynZzbOe4KhDeYcTNS3PDaeY="
    secret = base64.b64encode(hashlib.sha256((pw + salt).encode()).digest())
    expected = base64.b64encode(hashlib.sha256(secret + challenge.encode()).digest()).decode()
    assert auth_response(pw, salt, challenge) == expected


def test_websocket_config_write_keeps_password(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"server_enabled": False, "server_password": "keepme", "server_port": 4455}))
    cfg = write_websocket_config(4455, path)
    assert cfg.enabled and cfg.password == "keepme" and cfg.usable
    fresh = write_websocket_config(4455, tmp_path / "new.json")
    assert fresh.usable and len(fresh.password) >= 16
    assert read_websocket_config(tmp_path / "missing.json").exists is False


def test_ini_edit_keeps_other_keys(tmp_path):
    from ow_aim.core.obs_launcher import _set_ini_value

    ini = tmp_path / "user.ini"
    ini.write_text("\ufeff[General]\nPre19Defaults=false\nFirstRun=true\n\n[BasicWindow]\nSysTrayEnabled=true\n", encoding="utf-8")
    _set_ini_value(ini, "General", "FirstRun", "false")
    text = ini.read_text(encoding="utf-8-sig")
    assert "FirstRun=false" in text and "FirstRun=true" not in text
    assert "Pre19Defaults=false" in text and "SysTrayEnabled=true" in text
    fresh = tmp_path / "new.ini"
    _set_ini_value(fresh, "General", "FirstRun", "false")
    assert fresh.read_text(encoding="utf-8-sig").splitlines() == ["[General]", "FirstRun=false"]
