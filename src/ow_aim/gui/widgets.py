"""Reusable widgets: big record button, cards, banners, toasts."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import (
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import QColor, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ow_aim.gui import theme


def label(text: str = "", *, muted=False, faint=False, h1=False, h2=False, wrap=False) -> QLabel:
    lb = QLabel(text)
    for prop, on in (("muted", muted), ("faint", faint), ("h1", h1), ("h2", h2)):
        if on:
            lb.setProperty(prop, True)
    lb.setWordWrap(wrap)
    return lb


def button(text: str, *, primary=False, flat=False, on_click: Optional[Callable] = None) -> QPushButton:
    b = QPushButton(text)
    b.setCursor(Qt.PointingHandCursor)
    if primary:
        b.setProperty("primary", True)
    if flat:
        b.setProperty("flat", True)
    if on_click:
        b.clicked.connect(on_click)
    return b


class Card(QFrame):
    def __init__(self, title: str = "", subtitle: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(22, 18, 22, 20)
        self.body.setSpacing(12)
        if title:
            self.body.addWidget(label(title, h2=True))
        if subtitle:
            self.body.addWidget(label(subtitle, muted=True, wrap=True))


class RecordButton(QWidget):
    """Big round button. States: idle, busy, recording, disabled."""

    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(QSize(210, 210))
        self.setCursor(Qt.PointingHandCursor)
        self._mode = "idle"
        self._hover = False
        self._press = False
        self._pulse = 0.0
        self._spin = 0.0
        self._pulse_anim = QVariantAnimation(self, startValue=0.0, endValue=1.0, duration=1400, loopCount=-1)
        self._pulse_anim.valueChanged.connect(self._on_pulse)
        self._spin_timer = QTimer(self, interval=16)
        self._spin_timer.timeout.connect(self._on_spin)
        self.setToolTip("녹화 시작 / 중지")

    def mode(self) -> str:
        return self._mode

    def setMode(self, mode: str) -> None:
        if mode == self._mode:
            return
        self._mode = mode
        if mode == "recording":
            self._pulse_anim.start()
        else:
            self._pulse_anim.stop()
            self._pulse = 0.0
        if mode == "busy":
            self._spin_timer.start()
        else:
            self._spin_timer.stop()
        self.setCursor(Qt.PointingHandCursor if mode in ("idle", "recording") else Qt.ArrowCursor)
        self.update()

    def _on_pulse(self, v):
        self._pulse = float(v)
        self.update()

    def _on_spin(self):
        self._spin = (self._spin + 6) % 360
        self.update()

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self._press = False
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._mode in ("idle", "recording"):
            self._press = True
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self._press:
            self._press = False
            self.update()
            if self.rect().contains(e.position().toPoint()):
                self.clicked.emit()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        c = QPointF(w / 2, h / 2)
        R = min(w, h) / 2 - 14
        active = self._mode in ("idle", "recording")
        red = QColor(theme.RED)

        # glow
        if self._mode == "recording" or (self._hover and active):
            g = QRadialGradient(c, R + 14)
            glow = QColor(red)
            glow.setAlpha(70 if self._mode == "recording" else 40)
            g.setColorAt(0.75, glow)
            g.setColorAt(1.0, QColor(0, 0, 0, 0))
            p.setBrush(g)
            p.setPen(Qt.NoPen)
            p.drawEllipse(c, R + 14, R + 14)

        # pulse ring
        if self._mode == "recording":
            ring = QColor(red)
            ring.setAlphaF(max(0.0, 0.55 * (1 - self._pulse)))
            p.setPen(QPen(ring, 3))
            p.setBrush(Qt.NoBrush)
            rr = R + 2 + 10 * self._pulse
            p.drawEllipse(c, rr, rr)

        # base disc
        p.setPen(QPen(QColor(theme.BORDER), 2))
        p.setBrush(QColor(theme.SURFACE_2))
        p.drawEllipse(c, R, R)

        # outer track
        track = QColor(theme.SURFACE_3)
        p.setPen(QPen(track, 6))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(c, R - 9, R - 9)

        if self._mode == "busy":
            arc = QPen(red, 6)
            arc.setCapStyle(Qt.RoundCap)
            p.setPen(arc)
            rect = QRectF(c.x() - (R - 9), c.y() - (R - 9), 2 * (R - 9), 2 * (R - 9))
            p.drawArc(rect, int(-self._spin * 16), int(-100 * 16))

        inner = R * 0.52
        scale = 0.94 if self._press else (1.04 if self._hover and active else 1.0)
        if self._mode == "recording":
            p.setPen(Qt.NoPen)
            p.setBrush(red)
            p.drawEllipse(c, inner * scale, inner * scale)
            s = inner * 0.62 * scale
            p.setBrush(QColor("white"))
            p.drawRoundedRect(QRectF(c.x() - s / 2, c.y() - s / 2, s, s), s * 0.18, s * 0.18)
        else:
            col = QColor(red) if self._mode == "idle" else QColor("#5a2a30")
            if self._hover and self._mode == "idle":
                col = QColor("#ff5d6a")
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawEllipse(c, inner * scale, inner * scale)
            p.setBrush(QColor(255, 255, 255, 235 if self._mode == "idle" else 110))
            p.drawEllipse(c, inner * 0.28 * scale, inner * 0.28 * scale)
        p.end()


class StatusDot(QLabel):
    def __init__(self, color: str = theme.FAINT, parent=None):
        super().__init__(parent)
        self.setFixedSize(10, 10)
        self.set_color(color)

    def set_color(self, color: str) -> None:
        self.setPixmap(theme.dot_pixmap(color, 10))


class Banner(QFrame):
    """Inline message with an optional action button (used for 'needs action' states)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 12, 12, 12)
        lay.setSpacing(12)
        self.bar = QFrame()
        self.bar.setFixedWidth(4)
        lay.addWidget(self.bar)
        self.text = label(wrap=True)
        self.text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        lay.addWidget(self.text, 1)
        self.action = button("")
        self.action.hide()
        lay.addWidget(self.action)
        self._handler: Optional[Callable] = None
        self.action.clicked.connect(lambda: self._handler and self._handler())
        self.hide()

    def show_message(self, text: str, color: str = theme.ORANGE, action: str = "", handler: Optional[Callable] = None):
        self.bar.setStyleSheet(f"background: {color}; border-radius: 2px;")
        self.text.setText(text)
        self._handler = handler
        if action and handler:
            self.action.setText(action)
            self.action.show()
        else:
            self.action.hide()
        self.show()


class Toast(QFrame):
    """Small message that slides in at the top of the window and fades out."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setStyleSheet(f"QFrame#Card {{ background: {theme.SURFACE_3}; border-radius: 12px; }}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 10, 16, 10)
        self.dot = StatusDot()
        lay.addWidget(self.dot)
        self.text = label()
        lay.addWidget(self.text)
        self.effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.effect)
        self.anim = QPropertyAnimation(self.effect, b"opacity", self)
        self.anim.setEasingCurve(QEasingCurve.OutCubic)
        self.timer = QTimer(self, singleShot=True)
        self.timer.timeout.connect(self._fade_out)
        self.hide()

    def show_text(self, text: str, color: str = theme.GREEN, ms: int = 3500) -> None:
        self.dot.set_color(color)
        self.text.setText(text)
        self.adjustSize()
        parent = self.parentWidget()
        self.move((parent.width() - self.width()) // 2, 18)
        self.raise_()
        self.show()
        self.anim.stop()
        self.anim.setDuration(180)
        self.anim.setStartValue(0.0)
        self.anim.setEndValue(1.0)
        self.anim.start()
        self.timer.start(ms)

    def _fade_out(self):
        self.anim.stop()
        self.anim.setDuration(400)
        self.anim.setStartValue(1.0)
        self.anim.setEndValue(0.0)
        try:
            self.anim.finished.disconnect()
        except (RuntimeError, TypeError):
            pass
        self.anim.finished.connect(self.hide)
        self.anim.start()


def format_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "—"
    s = int(seconds)
    h, m, s = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def format_clock(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def format_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"
