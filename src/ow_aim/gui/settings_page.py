"""Settings. Every change is saved immediately; OBS is re-synced automatically on the next recording."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QKeySequenceEdit,
    QLineEdit,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ow_aim.core import display, obs_launcher, winutil
from ow_aim.core.obs_setup import CAPTURE_METHODS, ENCODERS, NeedsAction
from ow_aim.gui import theme
from ow_aim.gui.ammo_flow import run_ammo_flow
from ow_aim.gui.context import AppContext
from ow_aim.gui.widgets import Card, button, label
from ow_aim.gui.workers import when_done

FPS_CHOICES = [("auto", "모니터 주사율과 같게 (권장)"), (60, "60"), (120, "120"), (144, "144"), (165, "165"), (240, "240")]


def _row(grid: QGridLayout, r: int, title: str, widget: QWidget, hint: str = "") -> None:
    t = label(title)
    t.setMinimumWidth(130)
    grid.addWidget(t, r, 0, Qt.AlignTop | Qt.AlignLeft)
    col = QVBoxLayout()
    col.setSpacing(4)
    col.addWidget(widget)
    if hint:
        col.addWidget(label(hint, faint=True, wrap=True))
    grid.addLayout(col, r, 1)


class SettingsPage(QWidget):
    def __init__(self, ctx: AppContext, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        cfg = ctx.cfg
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        root = QVBoxLayout(body)
        root.setContentsMargins(36, 28, 36, 28)
        root.setSpacing(16)
        root.addWidget(label("설정", h1=True))

        # ---- game screen ------------------------------------------------
        card = Card("게임 화면")
        g = QGridLayout()
        g.setHorizontalSpacing(18)
        g.setVerticalSpacing(14)
        self.monitor = QComboBox()
        self.monitor.currentIndexChanged.connect(self._monitor_changed)
        _row(g, 0, "게임 모니터", self.monitor, "오버워치를 띄우는 모니터. 녹화 해상도와 프레임률이 여기에 맞춰져요.")
        self.capture = QComboBox()
        for k, v in CAPTURE_METHODS.items():
            self.capture.addItem(v, k)
        self.capture.setCurrentIndex(max(0, self.capture.findData(cfg.get("obs.capture.method"))))
        self.capture.currentIndexChanged.connect(
            lambda: self._set("obs.capture.method", self.capture.currentData())
        )
        _row(
            g,
            1,
            "캡처 방식",
            self.capture,
            "창 캡처를 쓰려면 오버워치를 '테두리 없는 창 모드'로 실행하세요.",
        )
        ammo_box = QWidget()
        al = QHBoxLayout(ammo_box)
        al.setContentsMargins(0, 0, 0, 0)
        self.ammo_label = label("", muted=True)
        al.addWidget(self.ammo_label, 1)
        al.addWidget(button("지정 / 다시 지정", on_click=lambda: run_ammo_flow(ctx, self)))
        _row(g, 2, "탄창 영역", ammo_box, "해상도마다 위치가 달라서 해상도별로 한 번씩 지정해요.")
        card.body.addLayout(g)
        root.addWidget(card)

        # ---- recording --------------------------------------------------
        card = Card("녹화")
        g = QGridLayout()
        g.setHorizontalSpacing(18)
        g.setVerticalSpacing(14)
        folder = QWidget()
        fl = QHBoxLayout(folder)
        fl.setContentsMargins(0, 0, 0, 0)
        self.folder = QLineEdit(str(cfg.record_directory()))
        self.folder.setReadOnly(True)
        fl.addWidget(self.folder, 1)
        fl.addWidget(button("변경", on_click=self._pick_folder))
        fl.addWidget(button("열기", flat=True, on_click=lambda: winutil.open_in_explorer(cfg.record_directory(), select=False)))
        _row(g, 0, "저장 폴더", folder)

        q = QWidget()
        ql = QHBoxLayout(q)
        ql.setContentsMargins(0, 0, 0, 0)
        self.quality = QSlider(Qt.Horizontal)
        self.quality.setRange(18, 30)
        self.quality.setInvertedAppearance(True)
        self.quality.setValue(int(cfg.get("record.cqp", 24)))
        self.quality_label = label("", muted=True)
        self.quality_label.setMinimumWidth(170)
        self.quality.valueChanged.connect(self._quality_changed)
        self.quality.sliderReleased.connect(lambda: self._set("record.cqp", self.quality.value()))
        ql.addWidget(self.quality, 1)
        ql.addWidget(self.quality_label)
        _row(g, 1, "화질", q, "왼쪽일수록 파일이 작고, 오른쪽일수록 선명해요. 분석에는 22~26이면 충분해요.")
        self._quality_changed(self.quality.value())

        self.encoder = QComboBox()
        for k, v in ENCODERS.items():
            self.encoder.addItem(v, k)
        self.encoder.setCurrentIndex(max(0, self.encoder.findData(cfg.get("record.encoder"))))
        self.encoder.currentIndexChanged.connect(lambda: self._set("record.encoder", self.encoder.currentData()))
        _row(g, 2, "인코더", self.encoder, "녹화가 시작되지 않으면 H.264나 x264로 바꿔 보세요.")

        self.fps = QComboBox()
        for k, v in FPS_CHOICES:
            self.fps.addItem(v, k)
        self.fps.setCurrentIndex(max(0, self.fps.findData(cfg.get("record.fps", "auto"))))
        self.fps.currentIndexChanged.connect(lambda: self._set("record.fps", self.fps.currentData()))
        _row(g, 3, "프레임률", self.fps, "높을수록 에임 분석이 정밀해지지만 PC 부담이 커져요.")
        card.body.addLayout(g)
        root.addWidget(card)

        # ---- aim (for the sensitivity advice) -------------------------------
        card = Card("에임")
        g = QGridLayout()
        g.setHorizontalSpacing(18)
        g.setVerticalSpacing(14)
        self.sens = QDoubleSpinBox()
        self.sens.setRange(0.0, 100.0)
        self.sens.setDecimals(2)
        self.sens.setSingleStep(0.1)
        self.sens.setSpecialValueText("입력 안 함")
        self.sens.setValue(float(cfg.get("aim.sensitivity") or 0.0))
        self.sens.setMaximumWidth(160)
        self.sens.valueChanged.connect(self._aim_changed)
        _row(g, 0, "게임 감도", self.sens, "오버워치 설정의 감도(솔저: 76에 따로 정했다면 그 값). 앱은 게임 설정을 읽거나 바꾸지 않아요.")
        self.dpi = QSpinBox()
        self.dpi.setRange(0, 32000)
        self.dpi.setSingleStep(100)
        self.dpi.setSpecialValueText("입력 안 함")
        self.dpi.setValue(int(cfg.get("aim.dpi") or 0))
        self.dpi.setMaximumWidth(160)
        self.dpi.valueChanged.connect(self._aim_changed)
        _row(g, 1, "마우스 DPI", self.dpi, "마우스 프로그램에 나오는 값(예: 800, 1600).")
        self.cm360 = label("", muted=True)
        _row(g, 2, "한 바퀴 거리", self.cm360, "마우스를 이만큼 움직이면 제자리에서 한 바퀴 돌아요. 리포트의 감도 추천에 함께 나와요.")
        card.body.addLayout(g)
        root.addWidget(card)
        self._aim_changed(save=False)

        # ---- controls ---------------------------------------------------
        card = Card("조작")
        g = QGridLayout()
        g.setHorizontalSpacing(18)
        g.setVerticalSpacing(14)
        hk = QWidget()
        hl = QHBoxLayout(hk)
        hl.setContentsMargins(0, 0, 0, 0)
        self.hotkey = QKeySequenceEdit(QKeySequence(cfg.get("app.hotkey", "F9")))
        self.hotkey.setMaximumSequenceLength(1)
        self.hotkey.setMaximumWidth(200)
        self.hotkey.editingFinished.connect(self._hotkey_changed)
        hl.addWidget(self.hotkey)
        self.hotkey_status = label("", muted=True)
        hl.addWidget(self.hotkey_status, 1)
        _row(g, 0, "녹화 단축키", hk, "게임 중에도 동작해요. 키 입력을 엿보지 않고 Windows 단축키 등록만 사용해요.")
        self.sounds = QCheckBox("녹화 시작/중지할 때 효과음")
        self.sounds.setChecked(bool(cfg.get("app.sounds", True)))
        self.sounds.toggled.connect(lambda v: self._set("app.sounds", bool(v), refresh=False))
        _row(g, 1, "효과음", self.sounds)
        card.body.addLayout(g)
        root.addWidget(card)

        # ---- OBS --------------------------------------------------------
        card = Card("OBS")
        g = QGridLayout()
        g.setHorizontalSpacing(18)
        g.setVerticalSpacing(14)
        self.obs_info = label("", muted=True, wrap=True)
        _row(g, 0, "설치", self.obs_info)
        self.gpu = QCheckBox("OBS를 고성능 GPU로 실행 (노트북 권장)")
        self.gpu.toggled.connect(self._gpu_toggled)
        _row(g, 1, "그래픽", self.gpu, "노트북에서 꺼져 있으면 게임 화면이 검게 녹화되거나 NVENC를 못 쓸 수 있어요. OBS 재시작 후 적용돼요.")
        actions = QWidget()
        acl = QHBoxLayout(actions)
        acl.setContentsMargins(0, 0, 0, 0)
        self.apply_btn = button("OBS 설정 다시 적용", on_click=self._apply)
        acl.addWidget(self.apply_btn)
        acl.addWidget(button("설정 마법사 다시 실행", on_click=lambda: ctx.window and ctx.window.open_wizard()))
        acl.addStretch(1)
        _row(g, 2, "", actions)
        card.body.addLayout(g)
        root.addWidget(card)
        root.addStretch(1)

        self._loading = False
        self.reload()
        ctx.listeners.append(self.reload)

    # ------------------------------------------------------------------
    def reload(self) -> None:
        self._loading = True
        cfg = self.ctx.cfg
        mons = display.list_monitors()
        self.monitor.blockSignals(True)
        self.monitor.clear()
        selected = display.find_monitor(mons, cfg.get("app.monitor")) or display.pick_default_monitor(mons)
        for m in mons:
            self.monitor.addItem(m.label(), m.device)
        if selected:
            self.monitor.setCurrentIndex(max(0, self.monitor.findData(selected.device)))
        self.monitor.blockSignals(False)

        keys = cfg.ammo_resolutions()
        if keys:
            sel_res = f"{selected.width}x{selected.height}" if selected else ""
            parts = [f"{k.replace('x', '×')}{' ✓' if k == sel_res else ''}" for k in keys]
            self.ammo_label.setText("지정됨: " + ", ".join(parts))
            if selected and sel_res not in keys:
                self.ammo_label.setText(self.ammo_label.text() + f"  ·  {selected.width}×{selected.height}는 아직 없음")
        else:
            self.ammo_label.setText("아직 지정하지 않았어요")

        exe = obs_launcher.find_obs_exe()
        if exe:
            ver = obs_launcher.obs_version(exe)
            self.obs_info.setText(f"OBS Studio {ver or ''}  ·  {exe}")
            self.gpu.blockSignals(True)
            self.gpu.setChecked(obs_launcher.is_high_performance(exe))
            self.gpu.blockSignals(False)
            self.gpu.setEnabled(True)
        else:
            self.obs_info.setText("OBS Studio가 설치되어 있지 않아요 — obsproject.com 에서 설치해 주세요.")
            self.gpu.setEnabled(False)

        ok, msg = bool(self.ctx.hotkey.current), self.ctx.hotkey_message
        self.hotkey_status.setText(msg)
        self.hotkey_status.setStyleSheet(f"color: {theme.MUTED if ok else theme.ORANGE};")
        self._loading = False

    def _set(self, key: str, value, refresh: bool = True) -> None:
        if self._loading:
            return
        self.ctx.cfg.set(key, value)
        if refresh:
            self.ctx.service.refresh()
            if self.ctx.window:
                self.ctx.window.toast("저장했어요 · 다음 녹화부터 적용돼요", theme.GREEN, 2200)

    def _monitor_changed(self) -> None:
        if self._loading:
            return
        self.ctx.cfg.set("app.monitor", self.monitor.currentData())
        self.ctx.settings_changed()

    def _aim_changed(self, *_args, save: bool = True) -> None:
        from ow_aim.analysis.sensitivity import cm_per_360

        sens, dpi = self.sens.value(), self.dpi.value()
        if save:
            self.ctx.cfg.set("aim.sensitivity", round(sens, 2) if sens > 0 else None)
            self.ctx.cfg.set("aim.dpi", int(dpi) if dpi > 0 else None)
        cm = cm_per_360(sens, dpi)
        self.cm360.setText(f"{cm:.1f} cm  ·  eDPI {sens * dpi:.0f}" if cm else "감도와 DPI를 둘 다 넣으면 계산돼요")

    def _quality_changed(self, v: int) -> None:
        tag = " · 권장" if 22 <= v <= 26 else (" · 고화질" if v < 22 else " · 작은 파일")
        self.quality_label.setText(f"CQP {v}{tag}")

    def _pick_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "녹화 저장 폴더", str(self.ctx.cfg.record_directory()))
        if d:
            self.folder.setText(d)
            self._set("record.directory", d)
            self.ctx.settings_changed()

    def _hotkey_changed(self) -> None:
        text = self.hotkey.keySequence().toString(QKeySequence.PortableText)
        if not text:
            return
        ok, msg = self.ctx.hotkey.register(text)
        if ok:
            self.ctx.cfg.set("app.hotkey", text)
        else:
            prev = self.ctx.cfg.get("app.hotkey", "F9")
            self.ctx.hotkey.register(prev)
            self.hotkey.setKeySequence(QKeySequence(prev))
        self.ctx.hotkey_message = msg if ok else f"{msg} — {self.ctx.hotkey.current or '없음'} 유지"
        self.ctx.settings_changed()

    def _gpu_toggled(self, on: bool) -> None:
        exe = obs_launcher.find_obs_exe()
        if not exe or self._loading:
            return
        if on:
            obs_launcher.set_high_performance_gpu(exe)
            msg = "다음에 OBS가 켜질 때부터 고성능 GPU를 사용해요"
        else:
            obs_launcher.clear_gpu_preference(exe)
            msg = "OBS 그래픽 설정을 Windows 기본값으로 되돌렸어요"
        if self.ctx.window:
            self.ctx.window.toast(msg, theme.GREEN)

    def _apply(self) -> None:
        self.apply_btn.setEnabled(False)

        def done(_r):
            self.apply_btn.setEnabled(True)
            if self.ctx.window:
                self.ctx.window.toast("OBS 설정을 적용했어요", theme.GREEN)

        def fail(e):
            self.apply_btn.setEnabled(True)
            if self.ctx.window:
                msg = e.message if isinstance(e, NeedsAction) else str(e)
                self.ctx.window.toast(msg, theme.ORANGE, 6000)

        when_done(self.ctx.service.apply_setup(), done, fail)
