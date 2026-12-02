"""Render what a recorded frame will look like, from a full game screenshot and a layout."""

from __future__ import annotations

from PySide6.QtCore import QRect, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen

from ow_aim.core.layout import Layout


def compose_preview(screen: QImage, layout: Layout, outline: bool = True) -> QImage:
    W, H = layout.original_resolution
    if (screen.width(), screen.height()) != (W, H):
        screen = screen.scaled(W, H, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    fw, fh = layout.frame_size
    out = QImage(fw, fh, QImage.Format_RGB32)
    out.fill(QColor("#000000"))
    p = QPainter(out)
    regions = [(layout.main_frame, layout.main_source)]
    if layout.ammo_frame is not None and layout.ammo_source is not None:
        regions.append((layout.ammo_frame, layout.ammo_source))
    for frame, src in regions:
        p.drawImage(QRect(frame.x, frame.y, frame.w, frame.h), screen, QRect(src.x, src.y, src.w, src.h))
    if outline:
        pen = QPen(QColor(255, 70, 85, 160), 2)
        p.setPen(pen)
        for frame, _ in regions:
            p.drawRect(QRectF(frame.x + 1, frame.y + 1, frame.w - 2, frame.h - 2))
    p.end()
    return out
