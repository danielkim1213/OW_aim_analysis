"""적 학습 page: pick frames from recordings, correct the proposed boxes, train the detector."""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import traceback
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Qt, QThread, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ow_aim.gui import theme
from ow_aim.gui.context import AppContext
from ow_aim.gui.label_canvas import LabelCanvas
from ow_aim.gui.widgets import Card, button, label
from ow_aim.training.dataset import DONE, SKIP, TODO, Dataset, Item

log = logging.getLogger(__name__)
VIDEO_EXTS = {".mkv", ".mp4", ".mov"}
MIN_TO_TRAIN = 50

KIND_TEXT = {
    "hit": "명중 장면 — 표시된 자리(조준점)에서 총알이 맞았어요. 그 자리의 적은 꼭 상자로 표시해 주세요.",
    "fire": "사격 중 장면",
    "idle": "쏘지 않는 장면 — 화물, 거점 표시, 아군처럼 '적이 아닌 것'도 배워야 해서 넣었어요.",
}
RULES = (
    "• 빨간 테두리의 <b>적 영웅</b>마다 몸 상자 하나, 머리 상자 하나<br>"
    "• 몸이 일부 가려지면 <b>보이는 부분만</b>. 머리가 안 보이면 머리 상자는 없이<br>"
    "• 아군(파란 테두리), 화물·거점 표시, 빨간 효과, 포탑·방벽은 <b>상자 없이</b><br>"
    "• 점선 = 자동으로 제안된 상자, 실선 = 직접 고친 상자"
)
KEYS = "Enter 맞음·다음 · N 적 없음 · S 애매함 · 1 몸 · 2 머리 · Del 지우기 · R 처음 제안으로 · ← 이전 · Z 조준점 확대 · 휠 확대 · 오른쪽 끌기 이동"


def _pct(v) -> str:
    return "–" if v is None else f"{v * 100:.0f}%"


def training_tools_ready() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "ultralytics"))


# --------------------------------------------------------------------------- background sampling
class SampleWorker(QObject):
    progress = Signal(float, str)
    finished = Signal(int)
    failed = Signal(str)

    def __init__(self, videos: list[Path]):
        super().__init__()
        self.videos = videos

    def run(self) -> None:
        try:
            from ow_aim.analysis.enemy_model import EnemyModel, TorchEnemyModel, gpu_ready, model_path
            from ow_aim.training.dataset import Box
            from ow_aim.training.sample import sample_recording

            drafter = None
            if model_path() is not None:  # proposals from the trained model (graphics card when there is one)
                m = TorchEnemyModel() if gpu_ready() else EnemyModel(threads=4)
                drafter = lambda img: [Box(c, [round(v, 1) for v in b], "model", round(s, 3))  # noqa: E731
                                       for c, b, s in m.boxes(img, conf=0.35)]
            total = 0
            n = len(self.videos)
            for i, v in enumerate(self.videos):
                rep = lambda f, m, i=i: self.progress.emit((i + f) / n, f"{Path(v).name}: {m}")  # noqa: E731
                total += sample_recording(v, Dataset(), progress=rep, drafter=drafter)
            self.finished.emit(total)
        except Exception as e:  # noqa: BLE001
            log.error("sampling failed: %s", traceback.format_exc())
            self.failed.emit(str(e))


class SampleDialog(QDialog):
    def __init__(self, videos: list[Path], counts: dict[str, int], parent=None):
        super().__init__(parent)
        self.setWindowTitle("녹화에서 장면 뽑기")
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)
        lay.addWidget(label("학습에 쓸 장면을 뽑을 녹화를 고르세요", h2=True))
        lay.addWidget(label("분석이 안 된 녹화는 먼저 분석해요(경기 한 판에 몇 분). 이미 뽑은 장면은 다시 뽑지 않아요.",
                            muted=True, wrap=True))
        box = QWidget()
        bl = QVBoxLayout(box)
        bl.setContentsMargins(0, 0, 0, 0)
        self.checks: list[tuple[QCheckBox, Path]] = []
        for v in videos:
            n = counts.get(str(v), 0)
            analysed = (v.with_name(v.stem + ".analysis") / "events.json").exists()
            extra = f"뽑은 장면 {n}장" if n else ("분석 완료" if analysed else "분석 필요")
            cb = QCheckBox(f"{v.name}   ·   {extra}")
            cb.setChecked(n == 0)
            bl.addWidget(cb)
            self.checks.append((cb, v))
        bl.addStretch(1)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(box)
        sc.setMinimumHeight(220)
        lay.addWidget(sc)
        bb = QDialogButtonBox()
        ok = bb.addButton("뽑기", QDialogButtonBox.AcceptRole)
        ok.setProperty("primary", True)
        bb.addButton("취소", QDialogButtonBox.RejectRole)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def selected(self) -> list[Path]:
        return [v for cb, v in self.checks if cb.isChecked()]


# --------------------------------------------------------------------------- page
class LabelPage(QWidget):
    modelChanged = Signal()

    def __init__(self, ctx: AppContext, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.ds = Dataset()
        self.queue: list[str] = []
        self.history: list[str] = []
        self.cur: Optional[Item] = None
        self._thread: Optional[QThread] = None
        self._worker = None
        self.proc: Optional[QProcess] = None
        self._buf = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 16)
        root.setSpacing(10)
        head = QHBoxLayout()
        head.addWidget(label("적 학습", h1=True))
        head.addSpacing(12)
        self.stats = label("", muted=True)
        head.addWidget(self.stats)
        head.addStretch(1)
        self.sample_btn = button("녹화에서 장면 뽑기", flat=True, on_click=self.open_sampler)
        head.addWidget(self.sample_btn)
        self.train_btn = button("학습 시작", primary=True, on_click=self.start_training)
        head.addWidget(self.train_btn)
        root.addLayout(head)

        self.progress_row = QWidget()
        pr = QHBoxLayout(self.progress_row)
        pr.setContentsMargins(0, 0, 0, 0)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar_text = label("", muted=True)
        pr.addWidget(self.bar, 1)
        pr.addWidget(self.bar_text)
        self.progress_row.hide()
        root.addWidget(self.progress_row)

        self.stack = QStackedWidget()
        intro = Card(
            "적을 찾는 모델을 오버워치 화면으로 직접 가르쳐요",
            "1) '녹화에서 장면 뽑기'로 장면을 모아요. 자동으로 상자가 제안돼요.\n"
            "2) 장면마다 상자가 맞는지 확인하고 고쳐요(장면당 몇 초).\n"
            f"3) {MIN_TO_TRAIN}장 이상 확인하면 '학습 시작'. 그래픽카드로 학습하고, 다음 분석부터 새 모델을 써요.",
        )
        intro_wrap = QWidget()
        iw = QVBoxLayout(intro_wrap)
        iw.setContentsMargins(0, 6, 0, 0)
        iw.addWidget(intro)
        iw.addStretch(1)
        self.stack.addWidget(intro_wrap)

        work = QWidget()
        wl = QHBoxLayout(work)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.setSpacing(12)
        self.canvas = LabelCanvas()
        self.canvas.selectionChanged.connect(self._sync_class_buttons)
        wl.addWidget(self.canvas, 1)

        side = QWidget()
        side.setFixedWidth(290)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(8)
        self.done_bar = QProgressBar()
        self.done_bar.setTextVisible(False)
        self.done_bar.setFixedHeight(6)
        sl.addWidget(self.done_bar)
        self.done_text = label("", muted=True)
        sl.addWidget(self.done_text)
        self.item_text = label("", wrap=True)
        sl.addWidget(self.item_text)

        cls_row = QHBoxLayout()
        self.cls_group = QButtonGroup(self)
        self.cls_buttons = {}
        for key, text in (("body", "몸 상자  (1)"), ("head", "머리 상자  (2)")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setFocusPolicy(Qt.NoFocus)
            b.setCursor(Qt.PointingHandCursor)
            col = "#ff8c3c" if key == "body" else "#ffd840"
            b.setStyleSheet(f"QPushButton:checked {{ border: 1px solid {col}; color: {col}; }}")
            b.clicked.connect(lambda _=False, k=key: self.canvas.set_class(k))
            self.cls_group.addButton(b)
            self.cls_buttons[key] = b
            cls_row.addWidget(b)
        self.cls_buttons["body"].setChecked(True)
        sl.addLayout(cls_row)

        self.ok_btn = button("맞아요, 다음  (Enter)", primary=True, on_click=self.accept_item)
        sl.addWidget(self.ok_btn)
        row2 = QHBoxLayout()
        row2.addWidget(button("적 없음  (N)", on_click=self.no_enemy))
        row2.addWidget(button("애매함  (S)", flat=True, on_click=self.skip_item))
        sl.addLayout(row2)
        row3 = QHBoxLayout()
        row3.addWidget(button("← 이전", flat=True, on_click=self.back))
        row3.addWidget(button("처음 제안으로  (R)", flat=True, on_click=self.reset_item))
        sl.addLayout(row3)
        for b in side.findChildren(QPushButton):
            b.setFocusPolicy(Qt.NoFocus)
        rules = label(RULES, muted=True, wrap=True)
        rules.setTextFormat(Qt.RichText)
        sl.addWidget(rules)
        sl.addWidget(label(KEYS, faint=True, wrap=True))
        sl.addStretch(1)
        self.model_card = Card("학습한 모델", "")
        self.model_text = label("", muted=True, wrap=True)
        self.model_text.setTextFormat(Qt.RichText)
        self.model_card.body.addWidget(self.model_text)
        sl.addWidget(self.model_card)
        wl.addWidget(side)
        self.stack.addWidget(work)
        root.addWidget(self.stack, 1)

        # keys reach the page from the picture (which keeps the focus; the buttons never take it)
        self._keys = {
            Qt.Key_Return: self.accept_item, Qt.Key_Enter: self.accept_item, Qt.Key_N: self.no_enemy,
            Qt.Key_S: self.skip_item, Qt.Key_R: self.reset_item, Qt.Key_Left: self.back, Qt.Key_Backspace: self.back,
            Qt.Key_Delete: self.canvas.delete_selected, Qt.Key_1: lambda: self._pick_class("body"),
            Qt.Key_2: lambda: self._pick_class("head"), Qt.Key_Escape: self._deselect,
            Qt.Key_Z: self.canvas.toggle_zoom_crosshair,
        }
        for b in self.findChildren(QPushButton):
            b.setFocusPolicy(Qt.NoFocus)
        self.reload()

    def keyPressEvent(self, e) -> None:
        fn = self._keys.get(e.key())
        if fn is None or e.modifiers() & (Qt.ControlModifier | Qt.AltModifier) or self.stack.currentIndex() != 1:
            super().keyPressEvent(e)
            return
        fn()
        e.accept()

    # ------------------------------------------------------------------ data
    def reload(self) -> None:
        items = self.ds.items()
        self.queue = [i.id for i in self.ds.review_queue(items)]
        self.history = [h for h in self.history if self.ds.has(h)]
        self._update_stats(items)
        self._update_model_card()
        if self.cur is None or not self.ds.has(self.cur.id) or self.cur.status != TODO:
            self.next_item()
        self.stack.setCurrentIndex(1 if items else 0)

    def _update_stats(self, items: Optional[list[Item]] = None) -> None:
        st = self.ds.stats(items)
        self.stats.setText(f"확인 {st['done']} / 전체 {st['total']}장 · 몸 {st['bodies']} · 머리 {st['heads']}")
        self.done_bar.setRange(0, max(1, st["total"] - st["skip"]))
        self.done_bar.setValue(st["done"])
        left = max(0, MIN_TO_TRAIN - st["done"])
        self.done_text.setText(f"확인 {st['done']}장" + (f" · 학습까지 {left}장 더" if left else " · 학습할 수 있어요"))
        busy = self._busy()
        self.train_btn.setEnabled(st["done"] >= MIN_TO_TRAIN and not busy)
        self.sample_btn.setEnabled(not busy)

    def _update_model_card(self) -> None:
        from ow_aim.analysis.enemy_model import model_info, model_path

        if model_path() is None:
            self.model_text.setText("아직 없어요. 지금은 빨간 테두리 방식으로 적을 찾아요.")
            return
        info = model_info()
        used = info.get("use") is not False
        status = (f"<span style='color:{theme.GREEN}'>분석에 사용 중</span>" if used else
                  f"<span style='color:{theme.ORANGE}'>아직 테두리 방식이 나아서 분석엔 안 써요</span>")
        head = f"{info.get('created', '')[:8]} · 확인 {info.get('train_frames', 0) + info.get('val_frames', 0)}장으로 학습<br>{status}"
        a = info.get("anchor_eval") or {}
        m, o = a.get("model") or {}, a.get("outline") or {}
        if m:
            def cmp(key):
                return f"{_pct(m.get(key))} <span style='color:{theme.FAINT}'>(테두리 {_pct(o.get(key))})</span>"
            self.model_text.setText(
                f"{head}<br><br><b>맞힌 순간, 조준점이</b><br>"
                f"몸 상자 안: {cmp('body_inside')}<br>"
                f"머리 1° 안: {cmp('head_near')}<br>"
                f"<span style='color:{theme.FAINT}'>학습에 안 쓴 명중 몸 {m.get('body_n', 0)}발 · 머리 {m.get('head_n', 0)}발 기준</span>"
            )
            return
        ev = info.get("eval", {})
        mm, oo = ev.get("model", {}), ev.get("outline", {})
        def row(name, e):
            b, h = e.get("body", {}), e.get("head", {})
            return f"<b>{name}</b>: 몸 {_pct(b.get('recall'))} 찾음 · 머리 {_pct(h.get('recall'))} 찾음"
        self.model_text.setText(f"{head}<br>{row('새 모델', mm)}<br>{row('테두리 방식', oo)}<br>"
                                f"<span style='color:{theme.FAINT}'>떼어 둔 {mm.get('frames', 0)}장 기준</span>")

    # ------------------------------------------------------------------ review flow
    def _show(self, it: Item) -> None:
        self.cur = it
        pix = QPixmap(str(self.ds.image_path(it.id)))
        self.canvas.set_item(pix, it.boxes, it.anchors)
        state = {DONE: "  ·  확인함", SKIP: "  ·  애매함으로 표시함"}.get(it.status, "")
        name = Path(it.video).stem.replace("OW_", "")
        m, s = divmod(it.t, 60)
        self.item_text.setText(f"<b>{name}</b> · {int(m)}:{s:04.1f}{state}<br>{KIND_TEXT.get(it.kind, '')}")
        self.item_text.setTextFormat(Qt.RichText)
        self.canvas.setFocus()

    def next_item(self) -> None:
        while self.queue:
            iid = self.queue.pop(0)
            if not self.ds.has(iid):
                continue
            it = self.ds.load(iid)
            if it.status == TODO:
                self._show(it)
                return
        self.cur = None
        self.canvas.set_item(QPixmap(), [], [])
        self.canvas.pix = None
        self.item_text.setText("확인할 장면을 다 봤어요. 녹화를 더 뽑거나 학습을 시작하세요.")

    def _finish(self, status: str, boxes=None) -> None:
        if self.cur is None:
            return
        self.cur.boxes = self.canvas.boxes if boxes is None else boxes
        self.ds.mark(self.cur, status)
        self.history.append(self.cur.id)
        self.next_item()
        self._update_stats()

    def accept_item(self) -> None:
        self._finish(DONE)

    def no_enemy(self) -> None:
        self._finish(DONE, [])

    def skip_item(self) -> None:
        self._finish(SKIP)

    def back(self) -> None:
        if not self.history:
            return
        if self.cur is not None and self.cur.status == TODO:
            self.queue.insert(0, self.cur.id)
        self._show(self.ds.load(self.history.pop()))

    def reset_item(self) -> None:
        if self.cur is not None:
            self.canvas.set_item(self.canvas.pix, self.cur.draft, self.cur.anchors)

    def _pick_class(self, cls: str) -> None:
        self.cls_buttons[cls].setChecked(True)
        self.canvas.set_class(cls)

    def _deselect(self) -> None:
        self.canvas.sel = None
        self.canvas.update()

    def _sync_class_buttons(self) -> None:
        if self.canvas.sel is not None:
            cls = self.canvas.boxes[self.canvas.sel].cls
            self.cls_buttons[cls].setChecked(True)
            self.canvas.cls = cls

    # ------------------------------------------------------------------ background jobs
    def _busy(self) -> bool:
        return (self._thread is not None and self._thread.isRunning()) or (
            self.proc is not None and self.proc.state() != QProcess.NotRunning)

    def _set_progress(self, f: float, text: str) -> None:
        self.progress_row.show()
        self.bar.setValue(int(max(0.0, min(1.0, f)) * 1000))
        self.bar_text.setText(text)

    def _game_running(self) -> bool:
        from ow_aim.core.winutil import is_process_running

        if is_process_running("Overwatch.exe"):
            self._toast("게임이 켜져 있어서 지금은 하지 않을게요. 게임을 끈 뒤에 다시 눌러 주세요.", theme.ORANGE)
            return True
        return False

    def _toast(self, text: str, color: str = theme.GREEN) -> None:
        if self.ctx.window is not None:
            self.ctx.window.toast(text, color, 5000)

    def open_sampler(self) -> None:
        if self._busy() or self._game_running():
            return
        folder = self.ctx.cfg.record_directory()
        videos = []
        if folder.exists():
            videos = sorted((p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTS
                             and p.with_suffix(".meta.json").exists()), key=lambda p: p.stat().st_mtime, reverse=True)
        if not videos:
            self._toast("뽑을 녹화가 없어요. 먼저 녹화해 주세요.", theme.ORANGE)
            return
        counts: dict[str, int] = {}
        for it in self.ds.items():
            counts[it.video] = counts.get(it.video, 0) + 1
        counts = {str(Path(k)): v for k, v in counts.items()}
        dlg = SampleDialog(videos, counts, self)
        if dlg.exec() != QDialog.Accepted or not dlg.selected():
            return
        self._thread = QThread(self)
        self._worker = SampleWorker(dlg.selected())
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._set_progress)
        self._worker.finished.connect(self._sampled)
        self._worker.failed.connect(self._sample_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._set_progress(0.0, "장면 뽑는 중…")
        self._thread.start()
        self._update_stats()

    def _sampled(self, n: int) -> None:
        self.progress_row.hide()
        self._toast(f"장면 {n}장을 추가했어요" if n else "새로 뽑을 장면이 없었어요")
        self._thread = None
        self.reload()

    def _sample_failed(self, msg: str) -> None:
        self.progress_row.hide()
        self._thread = None
        self._toast(f"장면을 뽑지 못했어요: {msg}", theme.RED)
        self._update_stats()

    def start_training(self) -> None:
        if self._busy() or self._game_running():
            return
        if not training_tools_ready():
            self._toast("학습 도구가 설치되어 있지 않아요: pip install -e .[train]", theme.ORANGE)
            return
        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._train_output)
        self.proc.finished.connect(self._train_finished)
        self._buf = ""
        self._train_error = ""
        self._train_done: dict = {}
        from ow_aim.analysis.enemy_model import models_dir

        (models_dir() / "train.log").write_text("", encoding="utf-8")
        self._set_progress(0.0, "학습 준비 중…")
        self.proc.start(sys.executable, ["-m", "ow_aim.training.train"])
        self._update_stats()

    def _train_output(self) -> None:
        chunk = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        try:
            from ow_aim.analysis.enemy_model import models_dir

            with open(models_dir() / "train.log", "a", encoding="utf-8") as f:
                f.write(chunk)
        except OSError:
            pass
        self._buf += chunk
        *lines, self._buf = self._buf.split("\n")
        for ln in lines:
            ln = ln.strip()
            if not ln.startswith("@@"):
                continue
            try:
                d = json.loads(ln[2:])
            except ValueError:
                continue
            stage = d.get("stage")
            if stage == "train" and d.get("epochs"):
                self._set_progress(0.05 + 0.85 * d.get("epoch", 0) / d["epochs"], d.get("message", "학습 중…"))
            elif stage == "error":
                self._train_error = d.get("message", "")
            if stage == "done":
                self._train_done = d
            else:
                f = {"prepare": 0.02, "export": 0.9, "evaluate": 0.93, "reprioritise": 0.96, "done": 1.0}.get(stage, 0.5)
                self._set_progress(f, d.get("message", ""))

    def _train_finished(self, code: int, _status) -> None:
        self.progress_row.hide()
        if code == 0:
            from ow_aim.analysis.enemy_model import model_info

            if getattr(self, "_train_done", {}).get("kept_previous"):
                self._toast("새로 학습해 봤는데 이전 모델이 더 정확해서 이전 모델을 그대로 써요.", theme.ORANGE)
            elif model_info().get("use") is False:
                self._toast("학습했지만 아직 테두리 방식이 더 나아요. 장면을 더 확인하고 다시 학습해 주세요.", theme.ORANGE)
            else:
                self._toast("새 모델을 적용했어요. 다음 분석부터 새 모델로 적을 찾아요.")
            self.modelChanged.emit()
        else:
            self._toast(self._train_error or "학습이 중간에 멈췄어요. 로그를 확인해 주세요.", theme.RED)
        self.proc = None
        self.cur = None
        self.reload()
