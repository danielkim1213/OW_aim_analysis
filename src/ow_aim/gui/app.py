"""Entry point: `ow-aim` (or `python -m ow_aim`)."""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys

from PySide6.QtCore import Qt, QTimer
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

from ow_aim import APP_DISPLAY_NAME, APP_NAME
from ow_aim.core import winutil
from ow_aim.core.config import Config
from ow_aim.core.recorder import RecorderService
from ow_aim.gui import theme
from ow_aim.gui.context import AppContext
from ow_aim.gui.hotkey import GlobalHotkey
from ow_aim.gui.workers import ServiceBridge

SINGLE_INSTANCE_KEY = f"{APP_NAME}-single-instance"


def _setup_logging() -> None:
    log_dir = winutil.app_data_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(log_dir / "app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    if sys.stderr is not None:
        root.addHandler(logging.StreamHandler())


def _already_running() -> bool:
    sock = QLocalSocket()
    sock.connectToServer(SINGLE_INSTANCE_KEY)
    if sock.waitForConnected(300):
        sock.write(b"show")
        sock.flush()
        sock.waitForBytesWritten(300)
        sock.disconnectFromServer()
        return True
    return False


def _set_app_user_model_id() -> None:
    # taskbar groups/icons for our window instead of python.exe's
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"{APP_NAME}.app")
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    import multiprocessing

    multiprocessing.freeze_support()  # analysis runs worker processes (needed once packaged as an exe)
    try:  # QtWebEngine must be imported before the QApplication exists
        import PySide6.QtWebEngineWidgets  # noqa: F401
    except Exception:
        pass
    _set_app_user_model_id()
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_DISPLAY_NAME)
    app.setQuitOnLastWindowClosed(False)
    if _already_running():
        return 0
    _setup_logging()
    log = logging.getLogger("ow_aim")
    log.info("starting %s", APP_DISPLAY_NAME)

    server = QLocalServer()
    QLocalServer.removeServer(SINGLE_INSTANCE_KEY)
    server.listen(SINGLE_INSTANCE_KEY)

    app.setStyle("Fusion")
    app.setFont(theme.app_font())
    app.setStyleSheet(theme.stylesheet())
    app.setWindowIcon(theme.app_icon())

    cfg = Config()
    bridge = ServiceBridge()
    service = RecorderService(cfg, on_state=bridge.on_state, on_notice=bridge.on_notice)
    hotkey = GlobalHotkey()
    ctx = AppContext(cfg=cfg, service=service, bridge=bridge, hotkey=hotkey)
    ok, msg = hotkey.register(cfg.get("app.hotkey", "F9"))
    ctx.hotkey_message = msg
    if not ok:
        log.warning("hotkey: %s", msg)

    from ow_aim.gui.main_window import MainWindow

    win = MainWindow(ctx)
    hotkey.activated.connect(win.toggle_recording)

    def on_new_instance():
        conn = server.nextPendingConnection()
        if conn is not None:
            conn.readyRead.connect(lambda: (conn.readAll(), win.show_window()))

    server.newConnection.connect(on_new_instance)

    service.start()
    service.connect(launch=False)
    start_hidden = "--tray" in (argv or sys.argv)
    if not start_hidden:
        win.show()
    if cfg.is_first_run:
        QTimer.singleShot(400, win.open_wizard)

    code = app.exec()
    hotkey.unregister()
    service.shutdown()
    server.close()
    log.info("bye")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
