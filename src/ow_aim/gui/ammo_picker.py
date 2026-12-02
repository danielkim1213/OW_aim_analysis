"""Pick the ammo-counter region on a full game screenshot by dragging a box."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ow_aim.core.layout import Rect, normalize_rect
from ow_aim.gui import theme
from ow_aim.gui.widgets import button, label


class ImageSelectView(QWidget):
    """Image view: wheel = zoom at cursor, right/middle drag = pan, left drag = select."""

    selectionChanged = Signal(object)  # QRect in image pixels or None

    def __init__(self, image: QImage, parent=None):
        super().__init__(parent)
        self.image = image
        self.setMouseTracking(True)
        self.setMinimumSize(640, 380)
        self.setFocusPolicy(Qt.StrongFocus)
        self.scale = 1.0
        self.offset = QPointF(0, 0)
        self.selection: Optional[QRect] = None
        self._drag_start: Optional[QPointF] = None
        self._pan_start: Optional[tuple[QPointF, QPointF]] = None
        self._cursor_img: Optional[QPointF] = None
        self._fitted = False

    # coordinate helpers
    def to_img(self, p: QPointF) -> QPointF:
        return QPointF((p.x() - self.offset.x()) / self.scale, (p.y() - self.offset.y()) / self.scale)

    def to_view(self, p: QPointF) -> QPointF:
        return QPointF(p.x() * self.scale + self.offset.x(), p.y() * self.scale + self.offset.y())

    def fit(self) -> None:
        if self.image.isNull() or self.width() < 10:
            return
        self.scale = min(self.width() / self.image.width(), self.height() / self.image.height())
        self.offset = QPointF(
            (self.width() - self.image.width() * self.scale) / 2, (self.height() - self.image.height() * self.scale) / 2
        )
        self.update()

    def zoom_to(self, rect: QRect, margin: float = 3.0) -> None:
        """Zoom so `rect` (image px) appears enlarged with some context around it."""
        cx, cy = rect.center().x(), rect.center().y()
        target_w = max(rect.width() * margin, 200)
        self.scale = min(self.width() / target_w, 6.0)
        self.offset = QPointF(self.width() / 2 - cx * self.scale, self.height() / 2 - cy * self.scale)
        self.update()

    def set_selection(self, rect: Optional[QRect], emit: bool = True) -> None:
        self.selection = rect
        self.update()
        if emit:
            self.selectionChanged.emit(rect)

    # events
    def resizeEvent(self, e):
        if not self._fitted:
            self.fit()
            self._fitted = True
        super().resizeEvent(e)

    def wheelEvent(self, e):
        before = self.to_img(e.position())
        factor = 1.25 if e.angleDelta().y() > 0 else 0.8
        min_scale = min(self.width() / self.image.width(), self.height() / self.image.height()) * 0.8
        self.scale = max(min_scale, min(12.0, self.scale * factor))
        self.offset = QPointF(e.position().x() - before.x() * self.scale, e.position().y() - before.y() * self.scale)
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._drag_start = self.to_img(e.position())
        elif e.button() in (Qt.RightButton, Qt.MiddleButton):
            self._pan_start = (e.position(), QPointF(self.offset))
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        self._cursor_img = self.to_img(e.position())
        if self._pan_start is not None:
            start, off = self._pan_start
            d = e.position() - start
            self.offset = QPointF(off.x() + d.x(), off.y() + d.y())
        elif self._drag_start is not None:
            self.set_selection(self._rect_from(self._drag_start, self._cursor_img), emit=True)
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self._drag_start is not None:
            r = self._rect_from(self._drag_start, self.to_img(e.position()))
            self._drag_start = None
            self.set_selection(r if r.width() >= 4 and r.height() >= 4 else self.selection)
        elif self._pan_start is not None:
            self._pan_start = None
            self.setCursor(Qt.ArrowCursor)

    def leaveEvent(self, e):
        self._cursor_img = None
        self.update()

    def _rect_from(self, a: QPointF, b: QPointF) -> QRect:
        x0, x1 = sorted((a.x(), b.x()))
        y0, y1 = sorted((a.y(), b.y()))
        x0 = max(0, int(x0))
        y0 = max(0, int(y0))
        x1 = min(self.image.width(), int(round(x1)))
        y1 = min(self.image.height(), int(round(y1)))
        return QRect(x0, y0, max(0, x1 - x0), max(0, y1 - y0))

    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#08090c"))
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.scale < 2)
        target = QRectF(self.offset.x(), self.offset.y(), self.image.width() * self.scale, self.image.height() * self.scale)
        p.drawImage(target, self.image)
        if self.selection is not None and not self.selection.isEmpty():
            tl = self.to_view(QPointF(self.selection.topLeft()))
            vr = QRectF(tl.x(), tl.y(), self.selection.width() * self.scale, self.selection.height() * self.scale)
            shade = QColor(0, 0, 0, 120)
            full = QRectF(self.rect())
            p.fillRect(QRectF(full.left(), full.top(), full.width(), vr.top() - full.top()), shade)
            p.fillRect(QRectF(full.left(), vr.bottom(), full.width(), full.bottom() - vr.bottom()), shade)
            p.fillRect(QRectF(full.left(), vr.top(), vr.left() - full.left(), vr.height()), shade)
            p.fillRect(QRectF(vr.right(), vr.top(), full.right() - vr.right(), vr.height()), shade)
            p.setPen(QPen(QColor(theme.RED), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRect(vr)
        # magnifier loupe near the cursor
        if self._cursor_img is not None and self._pan_start is None:
            cx, cy = self._cursor_img.x(), self._cursor_img.y()
            src_half = 24
            src = QRectF(cx - src_half, cy - src_half, 2 * src_half, 2 * src_half)
            size = 150
            vp = self.to_view(self._cursor_img)
            lx = vp.x() + 24 if vp.x() + 24 + size < self.width() else vp.x() - 24 - size
            ly = vp.y() + 24 if vp.y() + 24 + size < self.height() else vp.y() - 24 - size
            dst = QRectF(lx, ly, size, size)
            p.setRenderHint(QPainter.SmoothPixmapTransform, False)
            p.fillRect(dst, QColor("#000"))
            p.drawImage(dst, self.image, src)
            p.setPen(QPen(QColor(255, 255, 255, 160), 1))
            p.drawLine(QPointF(dst.center().x(), dst.top()), QPointF(dst.center().x(), dst.bottom()))
            p.drawLine(QPointF(dst.left(), dst.center().y()), QPointF(dst.right(), dst.center().y()))
            p.setPen(QPen(QColor(theme.BORDER), 2))
            p.drawRect(dst)
        p.end()


class AmmoPickerDialog(QDialog):
    def __init__(self, image: QImage, initial: Optional[Rect] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("탄창 영역 지정")
        self.resize(1180, 760)
        self.image = image
        self.result_rect: Optional[Rect] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)
        root.addWidget(label("탄창 숫자를 상자로 감싸 주세요", h2=True))
        root.addWidget(
            label(
                f"화면 크기 {image.width()}×{image.height()} · 숫자(예: 30)가 모두 들어가도록 살짝 넉넉하게 드래그하세요.  "
                "마우스 휠 = 확대/축소, 오른쪽 버튼 드래그 = 이동",
                muted=True,
                wrap=True,
            )
        )

        body = QHBoxLayout()
        body.setSpacing(16)
        self.view = ImageSelectView(image)
        body.addWidget(self.view, 1)

        side = QVBoxLayout()
        side.setSpacing(10)
        side.addWidget(label("선택한 영역 (3배 확대)", muted=True))
        self.preview = QLabel()
        self.preview.setFixedSize(260, 150)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet(f"background: #08090c; border: 1px solid {theme.BORDER}; border-radius: 8px;")
        side.addWidget(self.preview)
        side.addWidget(label("미세 조정 (픽셀)", muted=True))
        self.spins: dict[str, QSpinBox] = {}
        grid = QVBoxLayout()
        for key, maxv in (("x", image.width()), ("y", image.height()), ("w", image.width()), ("h", image.height())):
            row = QHBoxLayout()
            name = label({"x": "X", "y": "Y", "w": "너비", "h": "높이"}[key], muted=True)
            name.setFixedWidth(40)
            row.addWidget(name, 0)
            sb = QSpinBox()
            sb.setRange(0, maxv)
            sb.valueChanged.connect(self._spin_changed)
            self.spins[key] = sb
            row.addWidget(sb, 1)
            grid.addLayout(row)
        side.addLayout(grid)
        side.addWidget(button("오른쪽 아래 확대", on_click=self._zoom_bottom_right))
        side.addWidget(button("전체 보기", on_click=self.view.fit))
        side.addStretch(1)
        body.addLayout(side)
        root.addLayout(body, 1)

        foot = QHBoxLayout()
        self.hint = label("", muted=True)
        foot.addWidget(self.hint, 1)
        foot.addWidget(button("취소", on_click=self.reject))
        self.ok = button("이 영역 사용", primary=True, on_click=self._accept)
        self.ok.setEnabled(False)
        foot.addWidget(self.ok)
        root.addLayout(foot)

        self.view.selectionChanged.connect(self._sel_changed)
        self._syncing = False
        if initial is not None:
            self.view.set_selection(QRect(initial.x, initial.y, initial.w, initial.h))

    def showEvent(self, e):
        super().showEvent(e)
        sel = self.view.selection
        if sel is not None and not sel.isEmpty():
            self.view.zoom_to(sel, margin=6)

    def _zoom_bottom_right(self):
        w, h = self.image.width(), self.image.height()
        self.view.zoom_to(QRect(int(w * 0.62), int(h * 0.72), int(w * 0.36), int(h * 0.26)), margin=1.05)

    def _sel_changed(self, r: Optional[QRect]):
        ok = r is not None and r.width() >= 6 and r.height() >= 6
        self.ok.setEnabled(ok)
        if r is None:
            self.preview.clear()
            return
        self._syncing = True
        for k, v in (("x", r.x()), ("y", r.y()), ("w", r.width()), ("h", r.height())):
            self.spins[k].setValue(v)
        self._syncing = False
        if ok:
            crop = self.image.copy(r)
            pm = crop.scaled(r.width() * 3, r.height() * 3, Qt.KeepAspectRatio, Qt.FastTransformation)
            pm = pm.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.FastTransformation)
            from PySide6.QtGui import QPixmap

            self.preview.setPixmap(QPixmap.fromImage(pm))
            self.hint.setText(f"{r.width()}×{r.height()} px @ ({r.x()}, {r.y()})")

    def _spin_changed(self):
        if self._syncing:
            return
        r = QRect(self.spins["x"].value(), self.spins["y"].value(), self.spins["w"].value(), self.spins["h"].value())
        r = r.intersected(QRect(0, 0, self.image.width(), self.image.height()))
        self.view.set_selection(r)

    def _accept(self):
        r = self.view.selection
        if r is None:
            return
        self.result_rect = normalize_rect(Rect(r.x(), r.y(), r.width(), r.height()), (self.image.width(), self.image.height()))
        self.accept()
