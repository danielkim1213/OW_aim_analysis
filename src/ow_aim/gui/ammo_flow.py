"""'탄창 영역 지정' flow: get a full game screenshot, then let the user box the ammo counter."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QVBoxLayout, QWidget

from ow_aim.core import winutil
from ow_aim.core.layout import Rect
from ow_aim.core.obs_setup import NeedsAction
from ow_aim.gui import theme
from ow_aim.gui.ammo_picker import AmmoPickerDialog
from ow_aim.gui.context import AppContext
from ow_aim.gui.widgets import button, label
from ow_aim.gui.workers import when_done


class ScreenshotSourceDialog(QDialog):
    """Choose where the game screenshot comes from."""

    def __init__(self, ctx: AppContext, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.ctx = ctx
        self.image: Optional[QImage] = None
        self.setWindowTitle("탄창 영역 지정")
        self.setMinimumWidth(560)
        root = QVBoxLayout(self)
        root.setContentsMargins(26, 22, 26, 22)
        root.setSpacing(14)
        root.addWidget(label("게임 화면이 필요해요", h2=True))
        root.addWidget(
            label(
                "탄창 숫자가 보이는 오버워치 화면 한 장으로 위치를 지정해요. "
                "오버워치를 켜 둔 상태라면 '게임 화면에서 가져오기'가 가장 간단해요 (연습장 추천).",
                muted=True,
                wrap=True,
            )
        )
        row = QHBoxLayout()
        row.setSpacing(10)
        self.from_game = button("게임 화면에서 가져오기", primary=True, on_click=self._from_game)
        self.from_file = button("스크린샷 파일 열기", on_click=self._from_file)
        row.addWidget(self.from_game)
        row.addWidget(self.from_file)
        root.addLayout(row)
        self.status = label("", muted=True, wrap=True)
        root.addWidget(self.status)
        root.addWidget(
            label(
                "팁: 게임 안에서 Print Screen 키로 찍은 스크린샷은 문서\\Overwatch\\ScreenShots 폴더에 저장돼요.",
                faint=True,
                wrap=True,
            )
        )
        foot = QHBoxLayout()
        foot.addStretch(1)
        foot.addWidget(button("취소", flat=True, on_click=self.reject))
        root.addLayout(foot)

    def _busy(self, on: bool, text: str = "") -> None:
        self.from_game.setEnabled(not on)
        self.from_file.setEnabled(not on)
        self.status.setStyleSheet(f"color: {theme.MUTED};")
        self.status.setText(text)
        self.setCursor(Qt.BusyCursor if on else Qt.ArrowCursor)

    def _from_game(self) -> None:
        self._busy(True, "OBS로 게임 화면을 가져오는 중… (OBS가 꺼져 있으면 자동으로 켜요)")

        def ok(result):
            png, _size = result
            img = QImage.fromData(png, "PNG")
            if img.isNull():
                self._fail("이미지를 읽지 못했어요. 다시 시도해 주세요.")
                return
            self.image = img
            self.accept()

        def err(e: BaseException):
            msg = e.message if isinstance(e, NeedsAction) else f"가져오지 못했어요: {e}"
            self._fail(msg)

        when_done(self.ctx.service.screenshot(), ok, err)

    def _fail(self, msg: str) -> None:
        self._busy(False)
        self.status.setStyleSheet(f"color: {theme.ORANGE};")
        self.status.setText(msg)

    def _from_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "오버워치 스크린샷 선택", str(winutil.overwatch_screenshot_folder()), "이미지 (*.png *.jpg *.jpeg *.bmp)"
        )
        if not path:
            return
        img = QImage(path)
        if img.isNull():
            self._fail("이미지를 열 수 없어요.")
            return
        self.image = img
        self.accept()


def run_ammo_flow(
    ctx: AppContext, parent: Optional[QWidget], on_saved: Optional[Callable[[tuple[int, int], Rect], None]] = None
) -> None:
    src = ScreenshotSourceDialog(ctx, parent)
    if src.exec() != QDialog.Accepted or src.image is None:
        return
    img = src.image.convertToFormat(QImage.Format_RGB32)
    res = (img.width(), img.height())
    picker = AmmoPickerDialog(img, ctx.cfg.ammo_for(res), parent)
    if picker.exec() != QDialog.Accepted or picker.result_rect is None:
        return
    ctx.cfg.set_ammo(res, picker.result_rect)
    ctx.last_screenshot = img
    if ctx.window is not None:
        ctx.window.toast(f"{res[0]}×{res[1]} 탄창 영역을 저장했어요", theme.GREEN)
    ctx.settings_changed()
    if on_saved:
        on_saved(res, picker.result_rect)
