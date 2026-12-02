"""Dark theme, palette and painted icons (no image assets needed)."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap

BG = "#0e1014"
SURFACE = "#161920"
SURFACE_2 = "#1d2129"
SURFACE_3 = "#252a34"
BORDER = "#2b303b"
TEXT = "#e9ecf2"
MUTED = "#8a93a6"
FAINT = "#5c6577"
RED = "#ff4655"
RED_DARK = "#c9323f"
GREEN = "#3ddc97"
ORANGE = "#ffb020"
BLUE = "#4c8dff"

_QSS_TEMPLATE = """
* {{ outline: none; }}
QWidget {{ color: {TEXT}; font-size: 10pt; }}
QMainWindow, QDialog, QStackedWidget > QWidget {{ background: {BG}; }}
QLabel {{ background: transparent; }}
QLabel[muted="true"] {{ color: {MUTED}; }}
QLabel[faint="true"] {{ color: {FAINT}; }}
QLabel[h1="true"] {{ font-size: 18pt; font-weight: 600; }}
QLabel[h2="true"] {{ font-size: 12.5pt; font-weight: 600; }}
QFrame#Card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; }}
QFrame#Card QLabel, QFrame#Card QCheckBox, QFrame#Card QRadioButton {{ background: transparent; }}
QFrame#Sidebar {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
QFrame#Sidebar QLabel {{ background: transparent; }}

QPushButton {{
    background: {SURFACE_3}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 9px; padding: 8px 16px; font-weight: 500;
}}
QPushButton:hover {{ background: #2e3440; border-color: #3a4150; }}
QPushButton:pressed {{ background: #232833; }}
QPushButton:disabled {{ color: {FAINT}; background: {SURFACE_2}; border-color: {SURFACE_3}; }}
QPushButton[primary="true"] {{ background: {RED}; border: none; color: white; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: #ff5d6a; }}
QPushButton[primary="true"]:pressed {{ background: {RED_DARK}; }}
QPushButton[primary="true"]:disabled {{ background: #5a2a30; color: #c9a3a7; }}
QPushButton[flat="true"] {{ background: transparent; border: none; color: {MUTED}; padding: 6px 10px; }}
QPushButton[flat="true"]:hover {{ color: {TEXT}; background: {SURFACE_2}; }}

QPushButton#NavButton {{
    background: transparent; border: none; border-radius: 10px; text-align: left;
    padding: 10px 14px; color: {MUTED}; font-size: 10.5pt; font-weight: 500;
}}
QPushButton#NavButton:hover {{ background: {SURFACE_2}; color: {TEXT}; }}
QPushButton#NavButton:checked {{ background: {SURFACE_3}; color: {TEXT}; font-weight: 600; }}

QComboBox, QLineEdit, QSpinBox, QKeySequenceEdit {{
    background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 10px;
    selection-background-color: {BLUE};
}}
QComboBox:hover, QLineEdit:hover, QSpinBox:hover {{ border-color: #3a4150; }}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus {{ border-color: {BLUE}; }}
QComboBox::drop-down {{ border: none; width: 28px; }}
QComboBox::down-arrow {{ image: url({ASSETS}/chevron.png); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {SURFACE_2}; border: 1px solid {BORDER}; selection-background-color: {SURFACE_3}; padding: 4px; }}
QSpinBox::up-button, QSpinBox::down-button {{ width: 16px; border: none; background: transparent; }}

QCheckBox, QRadioButton {{ spacing: 10px; background: transparent; }}
QCheckBox::indicator {{ width: 18px; height: 18px; border-radius: 5px; border: 1px solid #454c5c; background: {SURFACE_2}; }}
QCheckBox::indicator:checked {{ background: {RED}; border-color: {RED}; image: url({ASSETS}/check.png); }}
QRadioButton::indicator {{ width: 18px; height: 18px; border: none; background: transparent; image: url({ASSETS}/radio_off.png); }}
QRadioButton::indicator:checked {{ image: url({ASSETS}/radio_on.png); }}

QSlider::groove:horizontal {{ height: 4px; background: {SURFACE_3}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {RED}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; background: white; }}

QTableWidget {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; gridline-color: transparent; }}
QTableWidget::item {{ padding: 8px; border-bottom: 1px solid {SURFACE_2}; }}
QTableWidget::item:selected {{ background: {SURFACE_3}; color: {TEXT}; }}
QHeaderView::section {{ background: {SURFACE}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER}; padding: 8px; font-weight: 600; }}
QTableCornerButton::section {{ background: {SURFACE}; border: none; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {SURFACE_3}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {SURFACE_3}; border-radius: 4px; min-width: 30px; }}

QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 8px 16px; margin-right: 4px; border: none;
    border-bottom: 2px solid transparent; font-weight: 500; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {RED}; font-weight: 600; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:disabled {{ color: {FAINT}; }}
QToolTip {{ background: {SURFACE_3}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; border-radius: 6px; }}
QMenu {{ background: {SURFACE_2}; border: 1px solid {BORDER}; padding: 6px; border-radius: 8px; }}
QMenu::item {{ padding: 7px 22px; border-radius: 6px; }}
QMenu::item:selected {{ background: {SURFACE_3}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 8px; }}
QProgressBar {{ background: {SURFACE_3}; border: none; border-radius: 3px; height: 6px; }}
QProgressBar::chunk {{ background: {RED}; border-radius: 3px; }}
QMessageBox {{ background: {SURFACE}; }}
"""


def _write_assets() -> str:
    """Paint tiny indicator images once (QSS can only reference image files)."""
    from ow_aim.core import winutil

    d = winutil.app_data_dir() / "assets"
    d.mkdir(parents=True, exist_ok=True)

    def make(name: str, draw, base: int = 18) -> None:
        for scale, suffix in ((1, ""), (2, "@2x")):
            pm = QPixmap(base * scale, base * scale)
            pm.fill(Qt.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.Antialiasing)
            p.scale(scale, scale)
            draw(p, base)
            p.end()
            pm.save(str(d / f"{name}{suffix}.png"))

    def check(p, s):
        pen = QPen(QColor("white"), 2.2)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.drawPath(check_path(QRectF(1, 1, s - 2, s - 2)))

    def radio(on):
        def draw(p, s):
            p.setPen(QPen(QColor(RED if on else "#454c5c"), 1.4))
            p.setBrush(QColor(SURFACE_2))
            p.drawEllipse(QRectF(1, 1, s - 2, s - 2))
            if on:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(RED))
                p.drawEllipse(QRectF(s * 0.28, s * 0.28, s * 0.44, s * 0.44))
        return draw

    def chevron(p, s):
        pen = QPen(QColor(MUTED), 1.8)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.drawPolyline([QPointF(s * 0.22, s * 0.38), QPointF(s * 0.5, s * 0.64), QPointF(s * 0.78, s * 0.38)])

    make("check", check)
    make("radio_off", radio(False))
    make("radio_on", radio(True))
    make("chevron", chevron, 12)
    return d.as_posix()


def stylesheet() -> str:
    """Final QSS (call after QApplication exists)."""
    return _QSS_TEMPLATE.format(ASSETS=_write_assets(), **{k: v for k, v in globals().items() if k.isupper()})


def app_font() -> QFont:
    f = QFont()
    f.setFamilies(["Segoe UI Variable Text", "Segoe UI", "Malgun Gothic"])
    f.setPointSizeF(10)
    f.setHintingPreference(QFont.PreferNoHinting)
    return f


def mono_font(size: float = 28) -> QFont:
    f = QFont()
    f.setFamilies(["Cascadia Mono", "Consolas", "Segoe UI"])
    f.setPointSizeF(size)
    f.setWeight(QFont.DemiBold)
    return f


def _crosshair_icon(size: int, fill: str, ring: str) -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    s = float(size)
    p.setBrush(QColor("#161920"))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(QRectF(0, 0, s, s), s * 0.22, s * 0.22)
    pen = QPen(QColor(ring), s * 0.07)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    c = QPointF(s / 2, s / 2)
    p.drawEllipse(c, s * 0.30, s * 0.30)
    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        p.drawLine(QPointF(c.x() + dx * s * 0.36, c.y() + dy * s * 0.36), QPointF(c.x() + dx * s * 0.44, c.y() + dy * s * 0.44))
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(fill))
    p.drawEllipse(c, s * 0.13, s * 0.13)
    p.end()
    return pm


def app_icon() -> QIcon:
    icon = QIcon()
    for s in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(_crosshair_icon(s, RED, "#e9ecf2"))
    return icon


def tray_icon(recording: bool) -> QIcon:
    icon = QIcon()
    for s in (16, 24, 32, 64):
        icon.addPixmap(_crosshair_icon(s, RED if recording else "#8a93a6", RED if recording else "#e9ecf2"))
    return icon


def dot_pixmap(color: str, size: int = 10) -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(QColor(color)))
    p.drawEllipse(QRectF(0, 0, size, size))
    p.end()
    return pm


def check_path(rect: QRectF) -> QPainterPath:
    path = QPainterPath()
    path.moveTo(rect.left() + rect.width() * 0.2, rect.top() + rect.height() * 0.55)
    path.lineTo(rect.left() + rect.width() * 0.42, rect.top() + rect.height() * 0.75)
    path.lineTo(rect.left() + rect.width() * 0.8, rect.top() + rect.height() * 0.3)
    return path
