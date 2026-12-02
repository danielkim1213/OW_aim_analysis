"""장면 다시보기: play the slowed-down highlight clips (best / typical / worst scene) with the aim HUD."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtWidgets import QButtonGroup, QComboBox, QHBoxLayout, QPushButton, QSlider, QStackedWidget, QVBoxLayout, QWidget

from ow_aim.analysis.highlights import load_highlights
from ow_aim.gui import theme
from ow_aim.gui.widgets import Card, button, label

try:
    from PySide6.QtMultimedia import QMediaPlayer
    from PySide6.QtMultimediaWidgets import QVideoWidget
except Exception:  # pragma: no cover
    QMediaPlayer = None
    QVideoWidget = None

# clip is already 4x slow (240 fps recorded, written at 60 fps); playback rate on top of that
SPEEDS = [("4배 느리게 (기본)", 1.0), ("8배 느리게", 0.5), ("16배 느리게", 0.25), ("실제 속도", 4.0)]
FRAME_MS = 1000 / 60


def _fmt(ms: int) -> str:
    s = max(0, ms) / 1000
    return f"{int(s // 60)}:{s % 60:04.1f}"


class ReplayPanel(QWidget):
    buildRequested = Signal()  # "다시보기 만들기" clicked

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dir: Optional[Path] = None
        self.scenes: list[dict] = []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.pages = QStackedWidget()
        outer.addWidget(self.pages)
        empty = Card("이 녹화는 아직 다시보기 영상이 없어요",
                     "가장 잘 쏜 장면, 중간 장면, 가장 못 쏜 장면을 골라 4배 슬로우 영상으로 만들어요. "
                     "이미 분석한 녹화라면 1분 안쪽으로 끝나요.")
        row = QHBoxLayout()
        self.build_btn = button("다시보기 만들기", primary=True, on_click=self.buildRequested.emit)
        row.addWidget(self.build_btn)
        row.addStretch(1)
        empty.body.addLayout(row)
        empty_wrap = QWidget()
        ew = QVBoxLayout(empty_wrap)
        ew.setContentsMargins(0, 10, 0, 0)
        ew.addWidget(empty)
        ew.addStretch(1)
        self.pages.addWidget(empty_wrap)
        content = QWidget()
        self.pages.addWidget(content)
        root = QVBoxLayout(content)
        root.setContentsMargins(0, 10, 0, 0)
        root.setSpacing(10)

        self.cards = QHBoxLayout()
        self.cards.setSpacing(10)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.group.idClicked.connect(self.select)
        root.addLayout(self.cards)

        if QMediaPlayer is None:
            root.addWidget(Card("영상 재생을 지원하지 않는 환경이에요", "분석 폴더의 highlight_*.mp4 파일을 직접 열어 보세요."))
            self.player = None
            return
        self.video = QVideoWidget()
        self.video.setMinimumHeight(320)
        self.video.setStyleSheet("background: #000; border-radius: 10px;")
        root.addWidget(self.video, 1)
        self.player = QMediaPlayer(self)
        self.player.setVideoOutput(self.video)
        self.player.positionChanged.connect(self._pos)
        self.player.durationChanged.connect(self._dur)
        self.player.playbackStateChanged.connect(self._state)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.play_btn = button("▶ 재생", primary=True, on_click=self.toggle)
        bar.addWidget(self.play_btn)
        bar.addWidget(button("처음부터", flat=True, on_click=self.restart))
        bar.addWidget(button("◀ 한 장", flat=True, on_click=lambda: self.step(-1)))
        bar.addWidget(button("한 장 ▶", flat=True, on_click=lambda: self.step(1)))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.sliderMoved.connect(lambda v: self.player.setPosition(v))
        bar.addWidget(self.slider, 1)
        self.time = label("0:00.0 / 0:00.0", muted=True)
        self.time.setMinimumWidth(110)
        bar.addWidget(self.time)
        self.speed = QComboBox()
        for name, rate in SPEEDS:
            self.speed.addItem(name, rate)
        self.speed.currentIndexChanged.connect(lambda: self.player.setPlaybackRate(float(self.speed.currentData())))
        bar.addWidget(self.speed)
        root.addLayout(bar)
        self.hint = label(
            "노란 점 = 적 머리, 주황 상자 = 적 몸, 노란 선 = 조준선에서 가장 가까운 적 머리까지의 각도. "
            "아래 막대의 눈금은 발사 (흰색 = 명중, 분홍 = 헤드샷, 회색 = 빗나감).",
            faint=True, wrap=True,
        )
        root.addWidget(self.hint)

    # ------------------------------------------------------------------
    def load(self, analysis_dir: Path) -> bool:
        self.dir = analysis_dir
        self.scenes = [s for s in load_highlights(analysis_dir) if (analysis_dir / s.get("file", "")).exists()]
        while self.cards.count():
            w = self.cards.takeAt(0).widget()
            if w is not None:
                self.group.removeButton(w)
                w.deleteLater()
        for i, sc in enumerate(self.scenes):
            b = QPushButton(f"{sc['label']}\n{sc['shots']}발 · 명중 {sc['hits']} · 헤드 {sc['headshots']}")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setMinimumHeight(54)
            b.setStyleSheet(
                f"QPushButton {{ text-align: left; padding: 8px 14px; border-radius: 10px; background: {theme.SURFACE_2}; }}"
                f"QPushButton:checked {{ background: {theme.SURFACE_3}; border: 1px solid {theme.RED}; }}"
            )
            self.group.addButton(b, i)
            self.cards.addWidget(b)
        if self.scenes and self.player is not None:
            self.group.button(0).setChecked(True)
            self.select(0, autoplay=False)
        self.pages.setCurrentIndex(1 if self.scenes else 0)
        return bool(self.scenes)

    def select(self, i: int, autoplay: bool = True) -> None:
        if self.player is None or not (0 <= i < len(self.scenes)) or self.dir is None:
            return
        self.player.stop()
        self.player.setSource(QUrl.fromLocalFile(str(self.dir / self.scenes[i]["file"])))
        self.player.setPlaybackRate(float(self.speed.currentData()))
        if autoplay:
            self.player.play()

    def toggle(self) -> None:
        if self.player is None:
            return
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            if self.player.position() >= max(0, self.player.duration() - 50):
                self.player.setPosition(0)
            self.player.play()

    def restart(self) -> None:
        if self.player is not None:
            self.player.setPosition(0)
            self.player.play()

    def step(self, n: int) -> None:
        if self.player is not None:
            self.player.pause()
            self.player.setPosition(int(max(0, self.player.position() + n * FRAME_MS)))

    def stop(self) -> None:
        if self.player is not None:
            self.player.stop()

    def _pos(self, ms: int) -> None:
        if not self.slider.isSliderDown():
            self.slider.setValue(ms)
        self.time.setText(f"{_fmt(ms)} / {_fmt(self.player.duration())}")

    def _dur(self, ms: int) -> None:
        self.slider.setRange(0, ms)

    def _state(self, st) -> None:
        self.play_btn.setText("⏸ 일시정지" if st == QMediaPlayer.PlayingState else "▶ 재생")
