import shutil
import time

import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QColor, QImage

from fake_obs import FakeLauncher, FakeObs
from ow_aim.core.config import Config, project_root
from ow_aim.core.display import Monitor
from ow_aim.core.layout import Rect, compute_layout
from ow_aim.core.recorder import Phase, RecorderService, RecorderState
from ow_aim.gui.ammo_picker import AmmoPickerDialog
from ow_aim.gui.context import AppContext
from ow_aim.gui.hotkey import GlobalHotkey, parse_hotkey
from ow_aim.gui.preview import compose_preview
from ow_aim.gui.workers import ServiceBridge

MONITOR = Monitor("\\\\.\\DISPLAY2", "Odyssey G40B", 1920, 1080, 0, 0, 240000, 1001)


@pytest.fixture
def ctx(qtbot, tmp_path, monkeypatch):
    default = tmp_path / "default.yaml"
    shutil.copy(project_root() / "config" / "default.yaml", default)
    cfg = Config(default, tmp_path / "local.yaml")
    cfg.set("record.directory", str(tmp_path / "videos"))
    obs = FakeObs()
    obs.output_path = str(tmp_path / "videos" / "OW_test.mkv")
    bridge = ServiceBridge()
    svc = RecorderService(
        cfg, on_state=bridge.on_state, on_notice=bridge.on_notice, client_factory=obs.factory,
        launcher=FakeLauncher(tmp_path / "profiles"), monitors=lambda: [MONITOR], port_probe=lambda h, p: True,
    )
    monkeypatch.setattr("ow_aim.core.display.list_monitors", lambda: [MONITOR])
    c = AppContext(cfg=cfg, service=svc, bridge=bridge, hotkey=GlobalHotkey())
    svc.start()
    yield c, obs
    svc.shutdown()


def test_parse_hotkey():
    assert parse_hotkey("F9") == (0, 0x78)
    assert parse_hotkey("Ctrl+Shift+R") == (0x2 | 0x4, ord("R"))
    with pytest.raises(ValueError):
        parse_hotkey("Ctrl+")


def test_main_window_records_end_to_end(qtbot, ctx):
    c, obs = ctx
    from ow_aim.gui.main_window import MainWindow

    c.cfg.set_ammo((1920, 1080), Rect(1640, 930, 120, 60))
    c.cfg.set("app.wizard_done", True)
    c.cfg.set("app.sounds", False)
    win = MainWindow(c)
    qtbot.addWidget(win)
    page = win.pages["record"]
    win.toggle_recording()
    qtbot.waitUntil(lambda: page.button.mode() == "recording", timeout=5000)
    assert page.clock.isVisibleTo(win)
    win.toggle_recording()
    qtbot.waitUntil(lambda: page.last_card.isVisibleTo(win), timeout=5000)
    assert "OW_test.mkv" in page.last_detail.text()
    win.tray.hide()


def test_needs_action_banner(qtbot, ctx):
    c, obs = ctx
    from ow_aim.gui.main_window import MainWindow

    c.cfg.set("app.wizard_done", True)
    win = MainWindow(c)
    qtbot.addWidget(win)
    page = win.pages["record"]
    page.apply_state(RecorderState(phase=Phase.NEEDS_ACTION, message="탄창 영역이 없어요", action="ammo"))
    assert page.banner.isVisibleTo(win) and page.banner.action.isVisibleTo(win)
    assert page.banner.action.text() == "탄창 영역 지정"
    win.tray.hide()


def test_wizard_builds(qtbot, ctx):
    c, _ = ctx
    from ow_aim.gui.setup_wizard import SetupWizard

    w = SetupWizard(c)
    qtbot.addWidget(w)
    assert w.next.isEnabled() is False  # must connect OBS first
    w.steps[0]._ok("33.0.3")
    assert w.next.isEnabled()


def test_ammo_picker_and_preview(qtbot):
    img = QImage(1920, 1080, QImage.Format_RGB32)
    img.fill(QColor("#334"))
    dlg = AmmoPickerDialog(img, Rect(1641, 931, 121, 61))
    qtbot.addWidget(dlg)
    dlg._accept()
    r = dlg.result_rect
    assert r.w % 2 == 0 and r.h % 2 == 0 and r.x == 1641
    frame = compose_preview(img, compute_layout((1920, 1080), r))
    assert (frame.width(), frame.height()) == compute_layout((1920, 1080), r).frame_size


def test_analysis_page_lists_and_shows_report(qtbot, ctx, tmp_path):
    c, _ = ctx
    from ow_aim.gui.analysis_page import AnalysisPage, report_file

    vids = tmp_path / "videos"
    vids.mkdir(exist_ok=True)
    a = vids / "OW_a.mkv"
    b = vids / "OW_b.mkv"
    a.write_bytes(b"x")
    b.write_bytes(b"y")
    report_file(b).parent.mkdir()
    report_file(b).write_text("<html><body>report</body></html>", encoding="utf-8")
    page = AnalysisPage(c)
    qtbot.addWidget(page)
    assert page.picker.count() == 2
    page.select(b)
    assert page.stack.currentIndex() == 1 and page.more.isVisibleTo(page) is not None
    page.select(a)
    assert page.stack.currentIndex() == 0  # not analysed yet -> empty state with the 분석하기 button
