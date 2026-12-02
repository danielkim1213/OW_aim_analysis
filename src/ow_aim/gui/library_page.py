"""Recording list: what's been recorded, with quality info from each .meta.json."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QFile, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QMessageBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ow_aim.core import winutil
from ow_aim.core.meta import meta_path_for, read_meta
from ow_aim.gui import theme
from ow_aim.gui.context import AppContext
from ow_aim.gui.widgets import button, format_duration, format_size, label

VIDEO_EXTS = {".mkv", ".mp4", ".mov"}
COLUMNS = ["녹화 시각", "길이", "해상도", "FPS", "놓친 프레임", "크기", "분석 정보", "분석"]


class LibraryPage(QWidget):
    def __init__(self, ctx: AppContext, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        root = QVBoxLayout(self)
        root.setContentsMargins(36, 28, 36, 28)
        root.setSpacing(14)

        head = QHBoxLayout()
        head.addWidget(label("기록", h1=True))
        head.addStretch(1)
        head.addWidget(button("새로고침", flat=True, on_click=self.refresh))
        head.addWidget(button("저장 폴더 열기", on_click=lambda: winutil.open_in_explorer(ctx.cfg.record_directory(), select=False)))
        root.addLayout(head)
        self.folder = label("", faint=True)
        root.addWidget(self.folder)

        self.stack = QStackedWidget()
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(False)
        self.table.verticalHeader().setDefaultSectionSize(42)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.itemDoubleClicked.connect(lambda _i: self._analyze())
        self.table.itemSelectionChanged.connect(self._sel_changed)
        self.stack.addWidget(self.table)

        empty = QWidget()
        el = QVBoxLayout(empty)
        el.addStretch(1)
        t = label("아직 녹화한 영상이 없어요", h2=True)
        t.setAlignment(Qt.AlignCenter)
        el.addWidget(t)
        s = label("녹화 화면에서 버튼을 누르거나 단축키로 녹화해 보세요.", muted=True)
        s.setAlignment(Qt.AlignCenter)
        el.addWidget(s)
        el.addStretch(1)
        self.stack.addWidget(empty)
        root.addWidget(self.stack, 1)

        foot = QHBoxLayout()
        self.info = label("", muted=True)
        foot.addWidget(self.info, 1)
        self.btn_analyze = button("분석하기", primary=True, on_click=self._analyze)
        foot.addWidget(self.btn_analyze)
        self.btn_play = button("재생", on_click=self._play)
        self.btn_show = button("파일 위치", on_click=self._show)
        self.btn_delete = button("휴지통으로", on_click=self._delete)
        for b in (self.btn_play, self.btn_show, self.btn_delete):
            foot.addWidget(b)
        root.addLayout(foot)
        self._paths: list[Path] = []
        self._sel_changed()
        ctx.listeners.append(self.refresh)

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()

    def _selected(self) -> Optional[Path]:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        return self._paths[rows[0].row()]

    def _sel_changed(self) -> None:
        on = self._selected() is not None
        for b in (self.btn_play, self.btn_show, self.btn_delete, self.btn_analyze):
            b.setEnabled(on)
        p = self._selected()
        if p is not None:
            from ow_aim.gui.analysis_page import report_file

            self.btn_analyze.setText("리포트 보기" if report_file(p).exists() else "분석하기")

    def refresh(self) -> None:
        folder = self.ctx.cfg.record_directory()
        self.folder.setText(str(folder))
        files = []
        if folder.exists():
            files = [p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTS and p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        self._paths = files
        self.table.setRowCount(len(files))
        total = 0
        for row, path in enumerate(files):
            st = path.stat()
            total += st.st_size
            meta = read_meta(path)
            when = datetime.fromtimestamp(st.st_mtime)
            if meta and meta.get("started_at"):
                try:
                    when = datetime.fromisoformat(meta["started_at"])
                except ValueError:
                    pass
            if meta:
                res = meta.get("original_resolution") or ["?", "?"]
                fps = (meta.get("fps") or {}).get("value")
                drop = (meta.get("obs_stats") or {}).get("drop_ratio")
                cells = [
                    when.strftime("%Y-%m-%d  %H:%M"),
                    format_duration(meta.get("duration_s")),
                    f"{res[0]}×{res[1]}",
                    f"{fps:.2f}" if fps else "—",
                    f"{drop * 100:.1f}%" if drop is not None else "—",
                    format_size(st.st_size),
                    "있음" if not meta.get("warnings") else "주의: " + ", ".join(meta["warnings"]),
                ]
                drop_color = theme.ORANGE if drop and drop > float(self.ctx.cfg.get("record.drop_warning_ratio", 0.05)) else None
            else:
                cells = [when.strftime("%Y-%m-%d  %H:%M"), "—", "—", "—", "—", format_size(st.st_size), "없음 (기본값 사용)"]
                drop_color = None
            from ow_aim.gui.analysis_page import report_file

            cells.append("완료" if report_file(path).exists() else "—")
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(path.name if col == 0 else text)
                if col == 4 and drop_color:
                    item.setForeground(QColor(theme.ORANGE))
                if col == 6 and not meta:
                    item.setForeground(QColor(theme.FAINT))
                self.table.setItem(row, col, item)
        self.stack.setCurrentIndex(0 if files else 1)
        self.info.setText(f"{len(files)}개 · {format_size(total)}" if files else "")
        self._sel_changed()

    def _analyze(self) -> None:
        p = self._selected()
        if p and self.ctx.window:
            self.ctx.window.analyze(p)

    def _play(self) -> None:
        p = self._selected()
        if p and p.exists():
            os.startfile(str(p))  # type: ignore[attr-defined]

    def _show(self) -> None:
        p = self._selected()
        if p:
            winutil.open_in_explorer(p)

    def _delete(self) -> None:
        p = self._selected()
        if not p:
            return
        ans = QMessageBox.question(self, "휴지통으로 이동", f"{p.name} 과(와) 분석 정보를 휴지통으로 옮길까요?")
        if ans != QMessageBox.Yes:
            return
        for f in (p, meta_path_for(p)):
            if f.exists():
                QFile.moveToTrash(str(f))
        self.refresh()
