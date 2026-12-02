"""First-run wizard: OBS -> monitor -> ammo region -> apply. About a minute, once."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QRadioButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ow_aim.core import display, obs_launcher
from ow_aim.core.display import format_hz
from ow_aim.core.layout import Layout
from ow_aim.core.obs_setup import ENCODERS, NeedsAction
from ow_aim.core.recorder import Phase, RecorderState
from ow_aim.gui import theme
from ow_aim.gui.ammo_flow import run_ammo_flow
from ow_aim.gui.context import AppContext
from ow_aim.gui.preview import compose_preview
from ow_aim.gui.widgets import button, label
from ow_aim.gui.workers import when_done

STEPS = ["OBS 연결", "게임 모니터", "탄창 영역", "적용"]


class StepHeader(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.items: list[tuple[QLabel, QLabel]] = []
        for i, name in enumerate(STEPS):
            num = QLabel(str(i + 1))
            num.setFixedSize(26, 26)
            num.setAlignment(Qt.AlignCenter)
            text = label(name)
            lay.addWidget(num)
            lay.addWidget(text)
            if i < len(STEPS) - 1:
                line = QFrame()
                line.setFixedHeight(2)
                line.setMinimumWidth(24)
                line.setStyleSheet(f"background: {theme.BORDER};")
                lay.addWidget(line, 1)
            self.items.append((num, text))

    def set_step(self, idx: int) -> None:
        for i, (num, text) in enumerate(self.items):
            if i < idx:
                num.setText("✓")
                num.setStyleSheet(f"background: {theme.GREEN}; color: #0e1014; border-radius: 13px; font-weight: 700;")
                text.setStyleSheet(f"color: {theme.MUTED};")
            elif i == idx:
                num.setText(str(i + 1))
                num.setStyleSheet(f"background: {theme.RED}; color: white; border-radius: 13px; font-weight: 700;")
                text.setStyleSheet(f"color: {theme.TEXT}; font-weight: 600;")
            else:
                num.setText(str(i + 1))
                num.setStyleSheet(f"background: {theme.SURFACE_3}; color: {theme.MUTED}; border-radius: 13px;")
                text.setStyleSheet(f"color: {theme.FAINT};")


class _Step(QWidget):
    def __init__(self, wizard: "SetupWizard", title: str, desc: str):
        super().__init__()
        self.wizard = wizard
        self.ctx = wizard.ctx
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 8, 0, 0)
        self.lay.setSpacing(14)
        self.lay.addWidget(label(title, h1=True))
        self.lay.addWidget(label(desc, muted=True, wrap=True))

    def entered(self) -> None: ...

    def can_next(self) -> bool:
        return True

    def leaving(self) -> None: ...


class ObsStep(_Step):
    def __init__(self, wizard):
        super().__init__(
            wizard,
            "OBS 연결",
            "녹화는 OBS가 하고, 이 앱은 OBS를 자동으로 설정·제어해요. OBS 메뉴를 직접 만질 필요는 없어요.",
        )
        self.exe = obs_launcher.find_obs_exe()
        box = QFrame()
        box.setObjectName("Card")
        bl = QVBoxLayout(box)
        bl.setContentsMargins(20, 16, 20, 16)
        bl.setSpacing(10)
        if self.exe:
            ver = obs_launcher.obs_version(self.exe) or ""
            bl.addWidget(label(f"✓  OBS Studio {ver} 설치됨", h2=True))
            bl.addWidget(label(str(self.exe), faint=True))
        else:
            bl.addWidget(label("OBS Studio가 설치되어 있지 않아요", h2=True))
            bl.addWidget(button("OBS 다운로드 페이지 열기", on_click=lambda: __import__("webbrowser").open("https://obsproject.com/download")))
        self.gpu = QCheckBox("OBS를 고성능 GPU(NVIDIA 등)로 실행 — 노트북이면 꼭 켜 두세요")
        self.gpu.setChecked(True)
        self.gpu.setEnabled(self.exe is not None)
        bl.addWidget(self.gpu)
        self.lay.addWidget(box)

        row = QHBoxLayout()
        self.connect_btn = button("OBS 연결하기", primary=True, on_click=self._connect)
        self.connect_btn.setEnabled(self.exe is not None)
        row.addWidget(self.connect_btn)
        row.addStretch(1)
        self.lay.addLayout(row)
        self.status = label("", muted=True, wrap=True)
        self.lay.addWidget(self.status)
        self.lay.addStretch(1)
        self.connected = False

    def entered(self):
        st = self.ctx.service.state
        if st.obs_version and st.phase not in (Phase.OFFLINE, Phase.CONNECTING):
            self._ok(st.obs_version)

    def _connect(self):
        if self.exe and self.gpu.isChecked() and not obs_launcher.is_high_performance(self.exe):
            obs_launcher.set_high_performance_gpu(self.exe)
            if obs_launcher.is_obs_running():
                self.status.setText("고성능 GPU 설정은 OBS를 다시 시작하면 적용돼요.")
        self.connect_btn.setEnabled(False)
        self.status.setStyleSheet(f"color: {theme.MUTED};")
        self.status.setText("OBS에 연결하는 중… (꺼져 있으면 자동으로 켜요. 처음엔 20초쯤 걸릴 수 있어요)")

        def ok(info):
            self._ok((info or {}).get("obsVersion", ""))

        def err(e):
            self.connect_btn.setEnabled(True)
            self.status.setStyleSheet(f"color: {theme.ORANGE};")
            msg = e.message if isinstance(e, NeedsAction) else str(e)
            if isinstance(e, NeedsAction) and e.code == "obs_restart":
                msg += "\nOBS를 닫은 뒤 'OBS 연결하기'를 다시 눌러 주세요."
            self.status.setText(msg)

        when_done(self.ctx.service.connect(launch=True), ok, err)

    def _ok(self, version: str):
        self.connected = True
        self.connect_btn.setEnabled(False)
        self.connect_btn.setText("연결됨")
        self.status.setStyleSheet(f"color: {theme.GREEN};")
        self.status.setText(f"✓  OBS {version} 에 연결됐어요. 다음으로 넘어가세요.")
        self.wizard.update_buttons()

    def can_next(self):
        return self.connected


class MonitorStep(_Step):
    def __init__(self, wizard):
        super().__init__(wizard, "게임 모니터", "오버워치를 띄우는 모니터를 골라 주세요. 녹화 해상도와 프레임률이 이 모니터에 맞춰져요.")
        self.group = QButtonGroup(self)
        self.box = QVBoxLayout()
        self.box.setSpacing(10)
        self.lay.addLayout(self.box)
        self.lay.addStretch(1)
        self.monitors: list[display.Monitor] = []

    def entered(self):
        while self.box.count():
            w = self.box.takeAt(0).widget()
            if w:
                w.deleteLater()
        for b in self.group.buttons():
            self.group.removeButton(b)
        self.monitors = display.list_monitors()
        current = display.find_monitor(self.monitors, self.ctx.cfg.get("app.monitor")) or display.pick_default_monitor(
            self.monitors
        )
        for i, m in enumerate(self.monitors):
            card = QFrame()
            card.setObjectName("Card")
            cl = QHBoxLayout(card)
            cl.setContentsMargins(18, 14, 18, 14)
            rb = QRadioButton(m.name or m.device)
            rb.setStyleSheet("font-weight: 600; font-size: 11pt;")
            self.group.addButton(rb, i)
            cl.addWidget(rb, 1)
            tags = [f"{m.width}×{m.height}", format_hz(m.refresh_hz)]
            if m.primary:
                tags.append("주 모니터")
            cl.addWidget(label("  ·  ".join(tags), muted=True))
            if current and m.device == current.device:
                rb.setChecked(True)
            self.box.addWidget(card)
        if not self.monitors:
            self.box.addWidget(label("모니터 정보를 읽지 못했어요.", muted=True))

    def selected(self) -> Optional[display.Monitor]:
        i = self.group.checkedId()
        return self.monitors[i] if 0 <= i < len(self.monitors) else None

    def can_next(self):
        return self.selected() is not None

    def leaving(self):
        m = self.selected()
        if m:
            self.ctx.cfg.set("app.monitor", m.device)


class AmmoStep(_Step):
    def __init__(self, wizard):
        super().__init__(
            wizard,
            "탄창 영역",
            "남은 탄 수(예: 30)가 표시되는 위치를 한 번 지정해요. 사격 이벤트를 찾는 데 쓰여요. "
            "오버워치를 켜 두면 게임 화면에서 바로 가져올 수 있어요.",
        )
        row = QHBoxLayout()
        self.btn = button("탄창 영역 지정하기", primary=True, on_click=self._pick)
        row.addWidget(self.btn)
        row.addStretch(1)
        self.lay.addLayout(row)
        self.status = label("", muted=True, wrap=True)
        self.lay.addWidget(self.status)
        self.crop = QLabel()
        self.crop.setAlignment(Qt.AlignLeft)
        self.lay.addWidget(self.crop)
        self.lay.addStretch(1)

    def _monitor(self) -> Optional[display.Monitor]:
        mons = display.list_monitors()
        return display.find_monitor(mons, self.ctx.cfg.get("app.monitor")) or display.pick_default_monitor(mons)

    def entered(self):
        self._refresh()

    def _refresh(self):
        m = self._monitor()
        res = m.resolution if m else None
        rect = self.ctx.cfg.ammo_for(res) if res else None
        if rect:
            self.status.setStyleSheet(f"color: {theme.GREEN};")
            self.status.setText(f"✓  {res[0]}×{res[1]} 탄창 영역: {rect.w}×{rect.h} px @ ({rect.x}, {rect.y})")
            self.btn.setText("다시 지정하기")
            img = self.ctx.last_screenshot
            if img is not None and (img.width(), img.height()) == res:
                crop = img.copy(rect.x, rect.y, rect.w, rect.h)
                pm = QPixmap.fromImage(crop).scaled(rect.w * 3, rect.h * 3, Qt.KeepAspectRatio, Qt.FastTransformation)
                self.crop.setPixmap(pm)
            else:
                self.crop.clear()
        else:
            self.status.setStyleSheet(f"color: {theme.MUTED};")
            self.status.setText(f"게임 모니터 해상도: {res[0]}×{res[1]}" if res else "")
            self.crop.clear()
        self.wizard.update_buttons()

    def _pick(self):
        def saved(res, _rect):
            m = self._monitor()
            if m and res != m.resolution:
                self.status.setText(
                    f"스크린샷은 {res[0]}×{res[1]}인데 게임 모니터는 {m.width}×{m.height}이에요. "
                    "게임을 모니터 해상도로 실행 중이라면 그 해상도의 화면으로 다시 지정해 주세요."
                )
            self._refresh()

        run_ammo_flow(self.ctx, self, on_saved=saved)

    def can_next(self):
        m = self._monitor()
        return bool(m and self.ctx.cfg.ammo_for(m.resolution))


class ApplyStep(_Step):
    def __init__(self, wizard):
        super().__init__(wizard, "적용", "OBS를 분석용 녹화에 맞게 설정해요. 기존 OBS 설정은 건드리지 않고 별도 프로필을 만들어요.")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.lay.addWidget(self.progress)
        self.status = label("", muted=True, wrap=True)
        self.lay.addWidget(self.status)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.lay.addWidget(self.preview, 1)
        self.summary = label("", muted=True, wrap=True)
        self.lay.addWidget(self.summary)
        self.retry = button("다시 시도", on_click=self._run)
        self.retry.hide()
        self.lay.addWidget(self.retry, 0, Qt.AlignLeft)
        self.done = False
        self.ctx.bridge.stateChanged.connect(self._on_state)

    def _on_state(self, s: RecorderState):
        if self.isVisible() and not self.done and s.phase == Phase.BUSY and s.message:
            self.status.setText(s.message)

    def entered(self):
        if not self.done:
            self._run()

    def _run(self):
        self.done = False
        self.retry.hide()
        self.progress.show()
        self.preview.clear()
        self.summary.setText("")
        self.status.setStyleSheet(f"color: {theme.MUTED};")
        self.status.setText("OBS 설정 적용 중…")
        when_done(self.ctx.service.apply_setup(), self._ok, self._err)

    def _ok(self, report):
        self.done = True
        self.progress.hide()
        applied = self.ctx.cfg.applied or {}
        warnings = list(getattr(report, "warnings", []) or [])
        self.status.setStyleSheet(f"color: {theme.GREEN if not warnings else theme.ORANGE};")
        self.status.setText("✓  준비 완료! 이제 버튼 하나로 녹화할 수 있어요." + ("\n" + "\n".join(warnings) if warnings else ""))
        try:
            lay = Layout.from_dict(applied["layout"])
        except (KeyError, TypeError):
            lay = None
        img = self.ctx.last_screenshot
        if lay is not None and img is not None and (img.width(), img.height()) == lay.original_resolution:
            frame = compose_preview(img, lay)
            pm = QPixmap.fromImage(frame)
            self.preview.setPixmap(pm.scaled(560, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.preview.setToolTip("녹화될 화면 예시 (가운데 영역 + 탄창 영역)")
        if lay is not None:
            fps = applied.get("fps", [0, 1])
            enc = ENCODERS.get((applied.get("encoder") or {}).get("id"), "")
            self.summary.setText(
                f"녹화 크기 {lay.frame_size[0]}×{lay.frame_size[1]}  ·  {fps[0] / fps[1]:.2f}fps  ·  {enc}\n"
                f"저장 위치: {applied.get('record_dir', '')}"
            )
        self.wizard.update_buttons()

    def _err(self, e):
        self.progress.hide()
        self.retry.show()
        self.status.setStyleSheet(f"color: {theme.ORANGE};")
        self.status.setText(e.message if isinstance(e, NeedsAction) else f"적용하지 못했어요: {e}")

    def can_next(self):
        return self.done


class SetupWizard(QDialog):
    def __init__(self, ctx: AppContext, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle("설정 마법사")
        self.resize(860, 620)
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 26, 32, 24)
        root.setSpacing(18)
        self.header = StepHeader()
        root.addWidget(self.header)
        self.stack = QStackedWidget()
        self.steps: list[_Step] = [ObsStep(self), MonitorStep(self), AmmoStep(self), ApplyStep(self)]
        for s in self.steps:
            self.stack.addWidget(s)
        root.addWidget(self.stack, 1)
        foot = QHBoxLayout()
        self.back = button("이전", flat=True, on_click=self._back)
        foot.addWidget(self.back)
        foot.addStretch(1)
        self.later = button("나중에 하기", flat=True, on_click=self.reject)
        foot.addWidget(self.later)
        self.next = button("다음", primary=True, on_click=self._next)
        foot.addWidget(self.next)
        root.addLayout(foot)
        self.idx = 0
        self._go(0)

    def _go(self, i: int) -> None:
        self.idx = i
        self.stack.setCurrentIndex(i)
        self.header.set_step(i)
        self.steps[i].entered()
        self.update_buttons()

    def update_buttons(self) -> None:
        last = self.idx == len(self.steps) - 1
        self.back.setVisible(self.idx > 0 and not (last and self.steps[-1].done))
        self.next.setText("완료" if last else "다음")
        self.next.setEnabled(self.steps[self.idx].can_next())
        self.later.setVisible(not last)

    def _back(self) -> None:
        if self.idx > 0:
            self._go(self.idx - 1)

    def _next(self) -> None:
        step = self.steps[self.idx]
        if not step.can_next():
            return
        step.leaving()
        if self.idx == len(self.steps) - 1:
            self.ctx.cfg.set("app.wizard_done", True)
            self.ctx.settings_changed()
            self.accept()
        else:
            self._go(self.idx + 1)
