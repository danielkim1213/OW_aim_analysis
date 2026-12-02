"""Main screen: one big record button."""

from __future__ import annotations

import time
import webbrowser
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ow_aim.core import obs_launcher, winutil
from ow_aim.core.display import format_hz
from ow_aim.core.obs_setup import NeedsAction
from ow_aim.core.recorder import Phase, RecorderState
from ow_aim.gui import theme
from ow_aim.gui.ammo_flow import run_ammo_flow
from ow_aim.gui.context import AppContext
from ow_aim.gui.widgets import Banner, Card, RecordButton, StatusDot, button, format_clock, format_duration, label
from ow_aim.gui.workers import when_done


class RecordPage(QWidget):
    def __init__(self, ctx: AppContext, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.state = RecorderState()
        self._last_video: Optional[str] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(36, 28, 36, 28)
        root.setSpacing(14)

        head = QHBoxLayout()
        head.addWidget(label("녹화", h1=True))
        head.addStretch(1)
        self.pill_dot = StatusDot()
        self.pill_text = label("OBS 확인 중…", muted=True)
        head.addWidget(self.pill_dot)
        head.addSpacing(6)
        head.addWidget(self.pill_text)
        root.addLayout(head)

        self.banner = Banner()
        root.addWidget(self.banner)
        root.addStretch(1)

        center = QVBoxLayout()
        center.setSpacing(8)
        center.setAlignment(Qt.AlignHCenter)
        self.button = RecordButton()
        self.button.clicked.connect(self._on_click)
        center.addWidget(self.button, 0, Qt.AlignHCenter)
        center.addSpacing(6)
        self.clock = label("00:00:00")
        self.clock.setFont(theme.mono_font(26))
        self.clock.setAlignment(Qt.AlignCenter)
        self.clock.setStyleSheet(f"color: {theme.TEXT};")
        center.addWidget(self.clock)
        self.status = label("", h2=True)
        self.status.setAlignment(Qt.AlignCenter)
        center.addWidget(self.status)
        self.sub = label("", muted=True, wrap=True)
        self.sub.setAlignment(Qt.AlignCenter)
        self.sub.setMinimumWidth(560)
        self.status.setMinimumWidth(560)
        center.addWidget(self.sub)

        chips = QHBoxLayout()
        chips.setAlignment(Qt.AlignHCenter)
        chips.setSpacing(10)
        self.chip_render = label("")
        self.chip_encode = label("")
        for c in (self.chip_render, self.chip_encode):
            c.setStyleSheet(self._chip_style(theme.MUTED))
            chips.addWidget(c)
        self.chips = QWidget()
        self.chips.setLayout(chips)
        center.addWidget(self.chips)
        root.addLayout(center)
        root.addStretch(1)

        self.last_card = Card()
        lc = QHBoxLayout()
        lc.setSpacing(12)
        text_col = QVBoxLayout()
        self.last_title = label("방금 저장한 녹화", h2=True)
        self.last_detail = label("", muted=True, wrap=True)
        self.last_warn = label("", wrap=True)
        self.last_warn.setStyleSheet(f"color: {theme.ORANGE};")
        text_col.addWidget(self.last_title)
        text_col.addWidget(self.last_detail)
        text_col.addWidget(self.last_warn)
        lc.addLayout(text_col, 1)
        lc.addWidget(button("파일 위치 열기", on_click=self._open_last))
        lc.addWidget(button("기록 보기", on_click=lambda: ctx.window and ctx.window.goto("library")))
        self.last_card.body.addLayout(lc)
        self.last_card.hide()
        root.addWidget(self.last_card)

        self.tick = QTimer(self, interval=250)
        self.tick.timeout.connect(self._update_clock)
        self.tick.start()
        ctx.listeners.append(self.refresh_texts)
        self.apply_state(self.state)

    @staticmethod
    def _chip_style(color: str) -> str:
        return (
            f"background: {theme.SURFACE_2}; border: 1px solid {theme.BORDER}; border-radius: 12px;"
            f" padding: 5px 12px; color: {color};"
        )

    # ------------------------------------------------------------------
    def _on_click(self) -> None:
        if self.ctx.cfg.is_first_run and self.state.phase != Phase.RECORDING:
            if self.ctx.window:
                self.ctx.window.open_wizard()
            return
        when_done(self.ctx.service.toggle(), on_err=self._on_error)

    def _on_error(self, e: BaseException) -> None:
        if isinstance(e, NeedsAction):
            return  # state + banner already show it
        if self.ctx.window:
            self.ctx.window.toast(f"문제가 생겼어요: {e}", theme.RED, 6000)

    def _open_last(self) -> None:
        if self._last_video:
            winutil.open_in_explorer(Path(self._last_video))

    def hotkey_hint(self) -> str:
        key = self.ctx.hotkey.current
        return f"{key} 키로 게임 중에도 시작/중지할 수 있어요" if key else (self.ctx.hotkey_message or "")

    def refresh_texts(self) -> None:
        self.apply_state(self.state)

    # ------------------------------------------------------------------
    def apply_state(self, s: RecorderState) -> None:
        self.state = s
        ph = s.phase
        recording = ph == Phase.RECORDING
        busy = ph in (Phase.BUSY, Phase.CONNECTING, Phase.STOPPING)
        self.button.setMode("recording" if recording else "busy" if busy else "idle")
        self.clock.setVisible(recording)
        self.chips.setVisible(recording)

        if ph == Phase.RECORDING:
            self.pill_dot.set_color(theme.RED)
            self.pill_text.setText("녹화 중")
        elif ph == Phase.READY:
            self.pill_dot.set_color(theme.GREEN)
            self.pill_text.setText(f"OBS {s.obs_version} 연결됨" if s.obs_version else "OBS 연결됨")
        elif ph in (Phase.BUSY, Phase.CONNECTING, Phase.STOPPING):
            self.pill_dot.set_color(theme.BLUE)
            self.pill_text.setText("작업 중…")
        elif ph == Phase.NEEDS_ACTION:
            self.pill_dot.set_color(theme.ORANGE)
            self.pill_text.setText("확인 필요")
        else:
            self.pill_dot.set_color(theme.FAINT)
            self.pill_text.setText("OBS 꺼짐")

        spec = ""
        if s.resolution and s.fps:
            spec = f"{s.resolution[0]}×{s.resolution[1]} · {format_hz(s.fps).replace('Hz', 'fps')}"

        if self.ctx.cfg.is_first_run and not recording:
            self.status.setText("처음 한 번만 설정하면 돼요")
            self.sub.setText("버튼을 누르면 설정 마법사가 열려요 (1~2분)")
        elif recording:
            self.status.setText("녹화 중")
            self.sub.setText(" · ".join(x for x in (spec, self.hotkey_hint()) if x))
        elif busy:
            self.status.setText(s.message or "잠시만요…")
            self.sub.setText("")
        elif ph == Phase.READY:
            self.status.setText("녹화 준비됨")
            parts = [spec] if spec else []
            if s.message and s.message != "준비됨":
                parts.append(s.message)
            elif s.game_visible is False:
                parts.append("오버워치를 켜면 화면이 자동으로 잡혀요")
            parts.append(self.hotkey_hint())
            self.sub.setText("\n".join(p for p in parts if p))
        elif ph == Phase.OFFLINE:
            self.status.setText("녹화 준비됨")
            self.sub.setText("\n".join(p for p in ("OBS는 녹화 버튼을 누르면 자동으로 켜져요", self.hotkey_hint()) if p))
        else:
            self.status.setText("확인이 필요해요")
            self.sub.setText("")

        self._update_banner(s)
        self._update_live(s)
        self._update_clock()

    def _update_banner(self, s: RecorderState) -> None:
        if s.phase != Phase.NEEDS_ACTION or not s.message:
            self.banner.hide()
            return
        w = self.ctx.window
        actions = {
            "ammo": ("탄창 영역 지정", lambda: run_ammo_flow(self.ctx, self)),
            "obs_missing": ("OBS 다운로드", lambda: webbrowser.open("https://obsproject.com/download")),
            "obs_restart": ("다시 시도", lambda: when_done(self.ctx.service.connect(True), on_err=self._on_error)),
            "retry": ("다시 시도", lambda: when_done(self.ctx.service.connect(True), on_err=self._on_error)),
            "connect": ("다시 시도", lambda: when_done(self.ctx.service.connect(True), on_err=self._on_error)),
            "encoder": ("설정 열기", lambda: w and w.goto("settings")),
            "start_failed": ("OBS 창 열기", obs_launcher.show_obs_window),
            "monitor": ("설정 열기", lambda: w and w.goto("settings")),
        }
        text, handler = actions.get(s.action or "", ("", None))
        self.banner.show_message(s.message, theme.ORANGE, text, handler)

    def _update_live(self, s: RecorderState) -> None:
        live = s.live or {}
        limit = float(self.ctx.cfg.get("record.drop_warning_ratio", 0.05))
        r = float(live.get("render_lag_ratio", 0.0))
        e = float(live.get("encode_skip_ratio", 0.0))
        self.chip_render.setText(f"렌더 지연 {r * 100:.1f}%")
        self.chip_encode.setText(f"인코딩 건너뜀 {e * 100:.1f}%")
        self.chip_render.setStyleSheet(self._chip_style(theme.ORANGE if r > limit else theme.MUTED))
        self.chip_encode.setStyleSheet(self._chip_style(theme.ORANGE if e > limit else theme.MUTED))

    def _update_clock(self) -> None:
        if self.state.phase == Phase.RECORDING and self.state.recording_started:
            self.clock.setText(format_clock(time.monotonic() - self.state.recording_started))

    # ------------------------------------------------------------------
    def on_notice(self, kind: str, payload: dict) -> None:
        if kind != "record_stopped":
            return
        video = payload.get("video")
        if not video:
            return
        self._last_video = video
        stats = payload.get("stats") or {}
        drop = stats.get("drop_ratio")
        parts = [Path(video).name, format_duration(payload.get("duration_s"))]
        if drop is not None:
            parts.append(f"놓친 프레임 {drop * 100:.1f}%")
        if not payload.get("meta"):
            parts.append("메타데이터 없음")
        self.last_detail.setText(" · ".join(parts))
        warn = payload.get("warning") or ""
        self.last_warn.setText(warn)
        self.last_warn.setVisible(bool(warn))
        self.last_card.show()
