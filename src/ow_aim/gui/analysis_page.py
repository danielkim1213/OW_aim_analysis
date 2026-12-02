"""분석 page: run the offline analysis on a recording in the background and show its report."""

from __future__ import annotations

import logging
import traceback
import webbrowser
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, Qt, QThread, QUrl, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QProgressBar, QStackedWidget, QTabWidget, QVBoxLayout, QWidget

from ow_aim.gui import theme
from ow_aim.gui.context import AppContext
from ow_aim.gui.replay import ReplayPanel
from ow_aim.gui.widgets import Card, button, label

log = logging.getLogger(__name__)

try:
    from PySide6.QtWebEngineWidgets import QWebEngineView
except Exception:  # pragma: no cover - WebEngine missing: fall back to the system browser
    QWebEngineView = None

VIDEO_EXTS = {".mkv", ".mp4", ".mov"}


def report_file(video: Path) -> Path:
    return video.with_name(video.stem + ".analysis") / "report.html"


class AnalysisWorker(QObject):
    progress = Signal(float, str)
    finished = Signal(str)  # report path
    failed = Signal(str)

    def __init__(self, video: Path, force: bool = False, clips_only: bool = False):
        super().__init__()
        self.video = video
        self.force = force
        self.clips_only = clips_only

    def run(self) -> None:
        try:
            from ow_aim.analysis.run import analyze, build_highlights

            report = lambda f, m: self.progress.emit(float(f), m)  # noqa: E731
            if self.clips_only:
                self.finished.emit(str(build_highlights(self.video, progress=report)))
                return
            a = analyze(self.video, force=self.force, progress=report)
            self.finished.emit(str(a.report_path))
        except Exception as e:  # noqa: BLE001 - shown to the user
            log.error("analysis failed: %s", traceback.format_exc())
            self.failed.emit(str(e))


class AnalysisPage(QWidget):
    def __init__(self, ctx: AppContext, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self._thread: Optional[QThread] = None
        self._worker: Optional[AnalysisWorker] = None
        self._current: Optional[Path] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(36, 28, 36, 20)
        root.setSpacing(12)
        head = QHBoxLayout()
        head.addWidget(label("분석", h1=True))
        head.addStretch(1)
        self.picker = QComboBox()
        self.picker.setMinimumWidth(320)
        self.picker.currentIndexChanged.connect(self._picked)
        head.addWidget(self.picker)
        self.run_btn = button("분석하기", primary=True, on_click=lambda: self.start(self._current, force=False))
        head.addWidget(self.run_btn)
        self.more = button("다시 분석", flat=True, on_click=lambda: self.start(self._current, force=True))
        head.addWidget(self.more)
        self.open_btn = button("브라우저에서 열기", flat=True, on_click=self._open_browser)
        head.addWidget(self.open_btn)
        root.addLayout(head)

        self.progress_row = QWidget()
        pr = QHBoxLayout(self.progress_row)
        pr.setContentsMargins(0, 0, 0, 0)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar_text = label("", muted=True)
        pr.addWidget(self.bar, 1)
        pr.addWidget(self.bar_text)
        self.progress_row.hide()
        root.addWidget(self.progress_row)

        self.stack = QStackedWidget()
        empty = Card("아직 분석 결과가 없어요",
                     "위에서 녹화를 고르고 '분석하기'를 누르세요. 8분 경기 기준 5~8분쯤 걸려요(녹화 파일만 사용, 게임과 무관).")
        self.empty_text = empty
        self.stack.addWidget(empty)
        # results: report + slow-motion replays of the best / typical / worst scene
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        if QWebEngineView is not None:
            self.web = QWebEngineView()
            self.web.page().setBackgroundColor(Qt.transparent)
            self.web.loadFinished.connect(self._force_dark)
            self.tabs.addTab(self.web, "리포트")
        else:
            self.web = None
            self.tabs.addTab(Card("리포트를 앱 안에서 보여줄 수 없어요", "'브라우저에서 열기'로 확인하세요."), "리포트")
        self.replay = ReplayPanel()
        self.replay.buildRequested.connect(lambda: self.start(self._current, clips_only=True))
        self.tabs.addTab(self.replay, "장면 다시보기")
        self.tabs.currentChanged.connect(lambda i: None if self.tabs.widget(i) is self.replay else self.replay.stop())
        self.stack.addWidget(self.tabs)
        root.addWidget(self.stack, 1)
        ctx.listeners.append(self.reload)
        self.reload()

    # ------------------------------------------------------------------
    def reload(self) -> None:
        folder = self.ctx.cfg.record_directory()
        files = []
        if folder.exists():
            files = sorted((p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTS), key=lambda p: p.stat().st_mtime, reverse=True)
        keep = self._current
        self.picker.blockSignals(True)
        self.picker.clear()
        for p in files:
            done = "✓ " if report_file(p).exists() else ""
            self.picker.addItem(f"{done}{p.name}", str(p))
        if keep is not None:
            i = self.picker.findData(str(keep))
            if i >= 0:
                self.picker.setCurrentIndex(i)
        self.picker.blockSignals(False)
        self._picked()

    def select(self, video: Path) -> None:
        i = self.picker.findData(str(video))
        if i < 0:
            self.reload()
            i = self.picker.findData(str(video))
        if i >= 0:
            self.picker.setCurrentIndex(i)
        self._picked()

    def _picked(self) -> None:
        data = self.picker.currentData()
        self._current = Path(data) if data else None
        busy = self._thread is not None
        has = self._current is not None
        rep = report_file(self._current) if has else None
        self.run_btn.setVisible(has and not (rep and rep.exists()))
        self.run_btn.setEnabled(has and not busy)
        self.more.setVisible(bool(rep and rep.exists()))
        self.more.setEnabled(not busy)
        self.open_btn.setVisible(bool(rep and rep.exists()))
        if rep and rep.exists():
            self._show(rep)
        else:
            self.stack.setCurrentIndex(0)

    def _show(self, rep: Path) -> None:
        if self.web is not None:
            self.web.load(QUrl.fromLocalFile(str(rep)))
        self.replay.load(rep.parent)  # no clips yet -> the tab offers to make them
        self.stack.setCurrentIndex(1)

    def _force_dark(self, ok: bool) -> None:
        if ok and self.web is not None:
            self.web.page().runJavaScript("document.documentElement.dataset.theme='dark';")

    def _open_browser(self) -> None:
        if self._current and report_file(self._current).exists():
            webbrowser.open(report_file(self._current).as_uri())

    # ------------------------------------------------------------------
    def start(self, video: Optional[Path], force: bool = False, clips_only: bool = False) -> None:
        if video is None or self._thread is not None:
            return
        self.select(video)
        self._thread = QThread(self)
        self._worker = AnalysisWorker(video, force, clips_only)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup)
        self.progress_row.show()
        self.bar.setValue(0)
        self.bar_text.setText("다시보기 영상 만드는 중…" if clips_only else "분석 시작…")
        self.run_btn.setEnabled(False)
        self.more.setEnabled(False)
        self._thread.start()

    def _on_progress(self, f: float, msg: str) -> None:
        self.bar.setValue(int(f * 1000))
        self.bar_text.setText(f"{msg}  {f * 100:.0f}%")

    def _on_done(self, path: str) -> None:
        self.progress_row.hide()
        if self.ctx.window:
            self.ctx.window.toast("분석이 끝났어요", theme.GREEN)
        self.reload()
        self._show(Path(path))

    def _on_failed(self, msg: str) -> None:
        self.progress_row.hide()
        if self.ctx.window:
            self.ctx.window.toast(f"분석하지 못했어요: {msg}", theme.RED, 8000)
        self._picked()

    def _cleanup(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
        if self._thread is not None:
            self._thread.deleteLater()
        self._worker = None
        self._thread = None
        self._picked()

    @property
    def busy(self) -> bool:
        return self._thread is not None
