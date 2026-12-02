"""Bridge between the recorder's worker thread and the Qt GUI thread."""

from __future__ import annotations

from concurrent.futures import Future
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, Signal

from ow_aim.core.recorder import RecorderState


class ServiceBridge(QObject):
    """Callbacks from the worker thread re-emitted as Qt signals (delivered on the GUI thread)."""

    stateChanged = Signal(object)  # RecorderState
    notice = Signal(str, object)  # kind, payload

    def on_state(self, state: RecorderState) -> None:
        self.stateChanged.emit(state)

    def on_notice(self, kind: str, payload: dict) -> None:
        self.notice.emit(kind, payload)


class _FutureWatcher(QObject):
    done = Signal(object, object)  # result, error


_live: set = set()


def when_done(
    future: Future,
    on_ok: Optional[Callable[[Any], None]] = None,
    on_err: Optional[Callable[[BaseException], None]] = None,
) -> None:
    """Run on_ok(result) / on_err(exc) on the GUI thread once `future` completes."""
    watcher = _FutureWatcher()
    _live.add(watcher)

    def finish(result, error):
        _live.discard(watcher)
        watcher.deleteLater()
        if error is not None:
            if on_err:
                on_err(error)
        elif on_ok:
            on_ok(result)

    watcher.done.connect(finish)

    def cb(f: Future):
        try:
            watcher.done.emit(f.result(), None)
        except BaseException as e:  # noqa: BLE001
            watcher.done.emit(None, e)

    future.add_done_callback(cb)
