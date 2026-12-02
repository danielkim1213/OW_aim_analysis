"""The picture you correct boxes on: draw, move, resize, delete; zoom with the wheel."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from ow_aim.training.dataset import Box

COLORS = {"body": QColor("#ff8c3c"), "head": QColor("#ffd840")}
ANCHOR_COLORS = {"body": QColor("#f0f0f0"), "head": QColor("#ff466e")}
HANDLE = 7.0  # px on screen
MIN_BOX = 3.0  # image px


class LabelCanvas(QWidget):
    changed = Signal()
    selectionChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(480, 320)
        self.pix: Optional[QPixmap] = None
        self.boxes: list[Box] = []
        self.anchors: list[dict] = []
        self.sel: Optional[int] = None
        self.cls = "body"
        self.zoom = 1.0
        self.center = QPointF(0, 0)  # image point shown at the widget centre
        self._drag = None
        self._mouse = QPointF(-1, -1)
        self.show_boxes = True

    # ---- content ---------------------------------------------------------------
    def set_item(self, pix: QPixmap, boxes: list[Box], anchors: list[dict]) -> None:
        self.pix = pix
        self.boxes = [Box(b.cls, list(b.box), b.src, b.conf) for b in boxes]
        self.anchors = list(anchors)
        self.sel = None
        self.reset_view()
        self.selectionChanged.emit()

    def reset_view(self) -> None:
        self.zoom = 1.0
        if self.pix is not None:
            self.center = QPointF(self.pix.width() / 2, self.pix.height() / 2)
        self.update()

    def toggle_zoom_crosshair(self) -> None:
        """Zoom 3x onto where the shot hit (the crosshair); again: back to the whole picture."""
        if self.pix is None:
            return
        if self.zoom > 1.01:
            self.reset_view()
            return
        a = self.anchors[0] if self.anchors else {"x": self.pix.width() / 2, "y": self.pix.height() / 2}
        self.zoom = 3.0
        self.center = QPointF(a["x"], a["y"])
        self._clamp_center()
        self.update()

    def set_class(self, cls: str) -> None:
        """Pick what new boxes are; with a box selected, also turns that box into this class."""
        self.cls = cls
        if self.sel is not None and self.boxes[self.sel].cls != cls:
            self.boxes[self.sel].cls = cls
            self.boxes[self.sel].src = "user"
            self.changed.emit()
        self.update()

    def delete_selected(self) -> bool:
        if self.sel is None:
            return False
        del self.boxes[self.sel]
        self.sel = None
        self.changed.emit()
        self.selectionChanged.emit()
        self.update()
        return True

    def clear_boxes(self) -> None:
        self.boxes = []
        self.sel = None
        self.changed.emit()
        self.update()

    # ---- geometry ----------------------------------------------------------------
    def _scale(self) -> float:
        if self.pix is None:
            return 1.0
        fit = min(self.width() / self.pix.width(), self.height() / self.pix.height())
        return fit * self.zoom

    def to_img(self, p: QPointF) -> QPointF:
        s = self._scale()
        return QPointF((p.x() - self.width() / 2) / s + self.center.x(), (p.y() - self.height() / 2) / s + self.center.y())

    def to_view(self, x: float, y: float) -> QPointF:
        s = self._scale()
        return QPointF((x - self.center.x()) * s + self.width() / 2, (y - self.center.y()) * s + self.height() / 2)

    def _view_rect(self, b: list[float]) -> QRectF:
        p1 = self.to_view(b[0], b[1])
        p2 = self.to_view(b[0] + b[2], b[1] + b[3])
        return QRectF(p1, p2)

    def _clamp_center(self) -> None:
        if self.pix is None:
            return
        self.center = QPointF(min(max(self.center.x(), 0), self.pix.width()), min(max(self.center.y(), 0), self.pix.height()))

    def _handle_at(self, p: QPointF) -> Optional[str]:
        if self.sel is None:
            return None
        r = self._view_rect(self.boxes[self.sel].box)
        pts = {
            "tl": r.topLeft(), "tr": r.topRight(), "bl": r.bottomLeft(), "br": r.bottomRight(),
            "t": QPointF(r.center().x(), r.top()), "b": QPointF(r.center().x(), r.bottom()),
            "l": QPointF(r.left(), r.center().y()), "r": QPointF(r.right(), r.center().y()),
        }
        for k, q in pts.items():
            if abs(q.x() - p.x()) <= HANDLE and abs(q.y() - p.y()) <= HANDLE:
                return k
        return None

    def _box_at(self, p: QPointF) -> Optional[int]:
        ip = self.to_img(p)
        hits = []
        for i, b in enumerate(self.boxes):
            x, y, w, h = b.box
            pad = HANDLE / self._scale() * 0.6
            if x - pad <= ip.x() <= x + w + pad and y - pad <= ip.y() <= y + h + pad:
                hits.append((w * h, i))
        return min(hits)[1] if hits else None  # smallest first: heads sit inside bodies

    # ---- painting ----------------------------------------------------------------
    def paintEvent(self, _e) -> None:
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing, True)
        qp.fillRect(self.rect(), QColor("#0a0c10"))
        if self.pix is None:
            qp.setPen(QColor("#5c6577"))
            qp.drawText(self.rect(), Qt.AlignCenter, "장면이 없어요")
            return
        qp.setRenderHint(QPainter.SmoothPixmapTransform, True)
        tgt = QRectF(self.to_view(0, 0), self.to_view(self.pix.width(), self.pix.height()))
        qp.drawPixmap(tgt, self.pix, QRectF(self.pix.rect()))

        # where a shot hit (the crosshair at the shot)
        for a in self.anchors:
            c = ANCHOR_COLORS.get(a["kind"], QColor("white"))
            p = self.to_view(a["x"], a["y"])
            qp.setPen(QPen(QColor(0, 0, 0, 160), 4))
            qp.drawEllipse(p, 11, 11)
            qp.setPen(QPen(c, 2))
            qp.drawEllipse(p, 11, 11)
            qp.drawLine(p + QPointF(-17, 0), p + QPointF(-6, 0))
            qp.drawLine(p + QPointF(6, 0), p + QPointF(17, 0))
            f = QFont(self.font())
            f.setPointSizeF(8.5)
            qp.setFont(f)
            qp.drawText(p + QPointF(14, -12), "머리 명중" if a["kind"] == "head" else "몸 명중")

        if self.show_boxes:
            for i, b in enumerate(self.boxes):
                r = self._view_rect(b.box)
                c = QColor(COLORS.get(b.cls, QColor("white")))
                selected = i == self.sel
                qp.setPen(QPen(QColor(0, 0, 0, 150), 4 if selected else 3))
                qp.drawRect(r)
                pen = QPen(c, 2.5 if selected else 1.6)
                if b.src != "user":
                    pen.setStyle(Qt.DashLine)  # proposal not touched yet
                qp.setPen(pen)
                if selected:
                    fill = QColor(c)
                    fill.setAlpha(40)
                    qp.setBrush(fill)
                qp.drawRect(r)
                qp.setBrush(Qt.NoBrush)
                if selected:
                    qp.setPen(QPen(QColor("#0a0c10"), 1))
                    qp.setBrush(c)
                    for q in (r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight(),
                              QPointF(r.center().x(), r.top()), QPointF(r.center().x(), r.bottom()),
                              QPointF(r.left(), r.center().y()), QPointF(r.right(), r.center().y())):
                        qp.drawRect(QRectF(q.x() - 3.5, q.y() - 3.5, 7, 7))
                    qp.setBrush(Qt.NoBrush)

        if self._drag and self._drag[0] == "new":
            a = self.to_view(self._drag[1].x(), self._drag[1].y())
            qp.setPen(QPen(COLORS[self.cls], 2, Qt.SolidLine))
            qp.drawRect(QRectF(a, self._mouse).normalized())
        elif self.rect().contains(self._mouse.toPoint()) and self._drag is None and self._box_at(self._mouse) is None:
            # guide lines for the new box's corner
            c = QColor(COLORS[self.cls])
            c.setAlpha(120)
            qp.setPen(QPen(c, 1, Qt.DashLine))
            qp.drawLine(QPointF(0, self._mouse.y()), QPointF(self.width(), self._mouse.y()))
            qp.drawLine(QPointF(self._mouse.x(), 0), QPointF(self._mouse.x(), self.height()))

        # zoom badge
        if self.zoom > 1.01:
            qp.setPen(QColor("#e9ecf2"))
            qp.drawText(QRectF(8, 6, 200, 20), Qt.AlignLeft, f"{self.zoom:.1f}배 확대 · 더블클릭: 원래대로")

    # ---- mouse -------------------------------------------------------------------
    def mousePressEvent(self, e) -> None:
        if self.pix is None:
            return
        self.setFocus()
        p = e.position()
        if e.button() in (Qt.RightButton, Qt.MiddleButton):
            self._drag = ("pan", p, QPointF(self.center))
            self.setCursor(Qt.ClosedHandCursor)
            return
        if e.button() != Qt.LeftButton:
            return
        h = self._handle_at(p)
        if h is not None:
            self._drag = ("resize", self.sel, h, list(self.boxes[self.sel].box))
            return
        i = self._box_at(p)
        if i is not None:
            self.sel = i
            self.selectionChanged.emit()
            self._drag = ("move", i, self.to_img(p), list(self.boxes[i].box))
            self.update()
            return
        ip = self.to_img(p)
        ip = QPointF(min(max(ip.x(), 0), self.pix.width()), min(max(ip.y(), 0), self.pix.height()))
        self._drag = ("new", ip)
        if self.sel is not None:
            self.sel = None
            self.selectionChanged.emit()
        self.update()

    def mouseMoveEvent(self, e) -> None:
        p = e.position()
        self._mouse = p
        d = self._drag
        if d is None:
            h = self._handle_at(p)
            if h in ("tl", "br"):
                self.setCursor(Qt.SizeFDiagCursor)
            elif h in ("tr", "bl"):
                self.setCursor(Qt.SizeBDiagCursor)
            elif h in ("t", "b"):
                self.setCursor(Qt.SizeVerCursor)
            elif h in ("l", "r"):
                self.setCursor(Qt.SizeHorCursor)
            elif self._box_at(p) is not None:
                self.setCursor(Qt.SizeAllCursor)
            else:
                self.setCursor(Qt.CrossCursor)
            self.update()
            return
        if d[0] == "pan":
            s = self._scale()
            self.center = d[2] - (p - d[1]) / s
            self._clamp_center()
        elif d[0] == "move":
            _, i, start, orig = d
            ip = self.to_img(p)
            dx, dy = ip.x() - start.x(), ip.y() - start.y()
            W, H = self.pix.width(), self.pix.height()
            x = min(max(orig[0] + dx, 0), W - orig[2])
            y = min(max(orig[1] + dy, 0), H - orig[3])
            self.boxes[i].box = [x, y, orig[2], orig[3]]
            self.boxes[i].src = "user"
        elif d[0] == "resize":
            _, i, h, orig = d
            ip = self.to_img(p)
            W, H = self.pix.width(), self.pix.height()
            x1, y1, x2, y2 = orig[0], orig[1], orig[0] + orig[2], orig[1] + orig[3]
            px, py = min(max(ip.x(), 0), W), min(max(ip.y(), 0), H)
            if "l" in h:
                x1 = min(px, x2 - MIN_BOX)
            if "r" in h:
                x2 = max(px, x1 + MIN_BOX)
            if "t" in h:
                y1 = min(py, y2 - MIN_BOX)
            if "b" in h:
                y2 = max(py, y1 + MIN_BOX)
            self.boxes[i].box = [x1, y1, x2 - x1, y2 - y1]
            self.boxes[i].src = "user"
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        d = self._drag
        self._drag = None
        self.setCursor(Qt.CrossCursor)
        if d is None:
            return
        if d[0] == "new":
            a = d[1]
            b = self.to_img(e.position())
            b = QPointF(min(max(b.x(), 0), self.pix.width()), min(max(b.y(), 0), self.pix.height()))
            r = QRectF(a, b).normalized()
            if r.width() >= MIN_BOX and r.height() >= MIN_BOX:
                self.boxes.append(Box(self.cls, [r.x(), r.y(), r.width(), r.height()], "user", None))
                self.sel = len(self.boxes) - 1
                self.selectionChanged.emit()
                self.changed.emit()
        elif d[0] in ("move", "resize"):
            self.changed.emit()
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        if self._box_at(e.position()) is None:
            self.reset_view()

    def wheelEvent(self, e) -> None:
        if self.pix is None:
            return
        p = e.position()
        before = self.to_img(p)
        step = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.zoom = min(8.0, max(1.0, self.zoom * step))
        after = self.to_img(p)
        self.center += before - after  # keep the point under the cursor in place
        self._clamp_center()
        self.update()

    def leaveEvent(self, _e) -> None:
        self._mouse = QPointF(-1, -1)
        self.update()
