"""Main window: sidebar navigation, pages, toasts, tray icon."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QCloseEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from ow_aim import APP_DISPLAY_NAME, __version__
from ow_aim.core.recorder import Phase, RecorderState
from ow_aim.gui import sounds, theme
from ow_aim.gui.context import AppContext
from ow_aim.gui.analysis_page import AnalysisPage
from ow_aim.gui.label_page import LabelPage
from ow_aim.gui.library_page import LibraryPage
from ow_aim.gui.record_page import RecordPage
from ow_aim.gui.settings_page import SettingsPage
from ow_aim.gui.setup_wizard import SetupWizard
from ow_aim.gui.widgets import Toast, label
from ow_aim.gui.workers import when_done

PAGES = [("record", "녹화"), ("library", "기록"), ("analysis", "분석"), ("label", "적 학습"), ("settings", "설정")]


class MainWindow(QMainWindow):
    def __init__(self, ctx: AppContext):
        super().__init__()
        self.ctx = ctx
        ctx.window = self
        self.setWindowTitle(APP_DISPLAY_NAME)
        self.setWindowIcon(theme.app_icon())
        self.resize(1000, 680)
        self.setMinimumSize(880, 600)
        self._quitting = False
        self._tray_hint_shown = False
        self._state = RecorderState()

        central = QWidget()
        self.setCentralWidget(central)
        row = QHBoxLayout(central)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)

        side = QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(210)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(14, 22, 14, 18)
        sl.setSpacing(4)
        brand = QHBoxLayout()
        icon = label()
        icon.setPixmap(theme.app_icon().pixmap(28, 28))
        brand.addWidget(icon)
        title = label("OW Aim")
        title.setStyleSheet("font-size: 13pt; font-weight: 700;")
        brand.addWidget(title)
        brand.addStretch(1)
        sl.addLayout(brand)
        sl.addSpacing(18)
        self.nav = QButtonGroup(self)
        self.nav_buttons: dict[str, QPushButton] = {}
        for key, text in PAGES:
            b = QPushButton(text)
            b.setObjectName("NavButton")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.goto(k))
            self.nav.addButton(b)
            self.nav_buttons[key] = b
            sl.addWidget(b)
        sl.addStretch(1)
        self.side_state = label("", muted=True, wrap=True)
        sl.addWidget(self.side_state)
        sl.addWidget(label(f"v{__version__} · 녹화된 파일만 분석", faint=True, wrap=True))
        row.addWidget(side)

        self.stack = QStackedWidget()
        self.pages = {
            "record": RecordPage(ctx),
            "library": LibraryPage(ctx),
            "analysis": AnalysisPage(ctx),
            "label": LabelPage(ctx),
            "settings": SettingsPage(ctx),
        }
        for p in self.pages.values():
            self.stack.addWidget(p)
        row.addWidget(self.stack, 1)
        self.toast_widget = Toast(central)
        self.goto("record")

        self._build_tray()
        ctx.bridge.stateChanged.connect(self._on_state)
        ctx.bridge.notice.connect(self._on_notice)

    # ------------------------------------------------------------------ navigation
    def goto(self, key: str) -> None:
        self.stack.setCurrentWidget(self.pages[key])
        self.nav_buttons[key].setChecked(True)
        self.show_window()

    def analyze(self, video) -> None:
        """Open the 분석 page and analyse `video` (or show its report if it exists)."""
        from pathlib import Path

        from ow_aim.gui.analysis_page import report_file

        page = self.pages["analysis"]
        self.goto("analysis")
        if report_file(Path(video)).exists():
            page.select(Path(video))
        else:
            page.start(Path(video))

    def toast(self, text: str, color: str = theme.GREEN, ms: int = 3500) -> None:
        self.toast_widget.show_text(text, color, ms)
        if not self.isVisible() and self.tray.isVisible():
            self.tray.showMessage(APP_DISPLAY_NAME, text, QSystemTrayIcon.Information, ms)

    def open_wizard(self) -> None:
        self.show_window()
        dlg = SetupWizard(self.ctx, self)
        dlg.exec()
        self.ctx.settings_changed()

    def show_window(self) -> None:
        if not self.isVisible():
            self.show()
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    # ------------------------------------------------------------------ tray
    def _build_tray(self) -> None:
        self.tray = QSystemTrayIcon(theme.tray_icon(False), self)
        self.tray.setToolTip(APP_DISPLAY_NAME)
        menu = QMenu()
        self.tray_toggle = QAction("녹화 시작", self)
        self.tray_toggle.triggered.connect(self.toggle_recording)
        menu.addAction(self.tray_toggle)
        open_action = QAction("창 열기", self)
        open_action.triggered.connect(self.show_window)
        menu.addAction(open_action)
        menu.addSeparator()
        quit_action = QAction("종료", self)
        quit_action.triggered.connect(self.quit_app)
        menu.addAction(quit_action)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._tray_activated)
        self.tray.show()

    def _tray_activated(self, reason) -> None:
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self.show_window()

    def toggle_recording(self) -> None:
        if self.ctx.cfg.is_first_run and self._state.phase != Phase.RECORDING:
            self.open_wizard()
            return

        def err(e):
            from ow_aim.core.obs_setup import NeedsAction

            sounds.play("error") if self.ctx.cfg.get("app.sounds", True) else None
            msg = e.message if isinstance(e, NeedsAction) else str(e)
            self.toast(msg, theme.ORANGE, 6000)

        when_done(self.ctx.service.toggle(), on_err=err)

    # ------------------------------------------------------------------ service events
    def _on_state(self, s: RecorderState) -> None:
        self._state = s
        self.pages["record"].apply_state(s)
        rec = s.phase == Phase.RECORDING
        self.tray.setIcon(theme.tray_icon(rec))
        hk = self.ctx.hotkey.current
        self.tray_toggle.setText(("녹화 중지" if rec else "녹화 시작") + (f"  ({hk})" if hk else ""))
        self.tray.setToolTip(f"{APP_DISPLAY_NAME} — {'녹화 중' if rec else '대기 중'}")
        if rec:
            self.side_state.setText("● 녹화 중")
            self.side_state.setStyleSheet(f"color: {theme.RED}; font-weight: 600;")
        else:
            self.side_state.setText("")

    def _on_notice(self, kind: str, payload: dict) -> None:
        play = bool(self.ctx.cfg.get("app.sounds", True))
        if kind == "record_started":
            if play:
                sounds.play("start")
            self.toast("녹화를 시작했어요", theme.RED, 2500)
        elif kind == "record_stopped":
            if play:
                sounds.play("stop")
            warn = payload.get("warning")
            self.toast(warn or "녹화를 저장했어요", theme.ORANGE if warn else theme.GREEN, 6000 if warn else 3500)
            self.pages["record"].on_notice(kind, payload)
            self.pages["library"].refresh()
            self.pages["analysis"].reload()
        elif kind == "error":
            if play:
                sounds.play("error")
            self.toast(payload.get("message", "문제가 생겼어요"), theme.RED, 6000)
        elif kind == "warning":
            self.toast(payload.get("message", ""), theme.ORANGE, 6000)

    # ------------------------------------------------------------------ close / quit
    def closeEvent(self, e: QCloseEvent) -> None:
        if self._quitting or not self.tray.isVisible():
            e.accept()
            return
        e.ignore()
        self.hide()
        if not self._tray_hint_shown:
            self._tray_hint_shown = True
            hk = self.ctx.hotkey.current
            self.tray.showMessage(
                APP_DISPLAY_NAME,
                "트레이에서 계속 실행 중이에요." + (f" {hk} 키로 녹화할 수 있어요." if hk else ""),
                QSystemTrayIcon.Information,
                4000,
            )

    def quit_app(self) -> None:
        if self._state.phase == Phase.RECORDING:
            box = QMessageBox(self)
            box.setWindowTitle("녹화 중이에요")
            box.setText("녹화를 멈추고 저장한 뒤 종료할까요?")
            stop = box.addButton("저장 후 종료", QMessageBox.AcceptRole)
            box.addButton("취소", QMessageBox.RejectRole)
            self.show_window()
            box.exec()
            if box.clickedButton() is not stop:
                return
            fut = self.ctx.service.stop_recording()
            try:
                fut.result(timeout=10)
            except Exception:
                pass
            # give OBS a moment to finish the file so the meta gets written
            QTimer.singleShot(2500, self._really_quit)
            self.toast("저장 중…", theme.BLUE)
            return
        self._really_quit()

    def _really_quit(self) -> None:
        from PySide6.QtWidgets import QApplication

        self._quitting = True
        self.tray.hide()
        self.close()
        QApplication.quit()
