"""Objects shared by all pages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Optional

from PySide6.QtGui import QImage

from ow_aim.core.config import Config
from ow_aim.core.recorder import RecorderService
from ow_aim.gui.hotkey import GlobalHotkey
from ow_aim.gui.workers import ServiceBridge

if TYPE_CHECKING:
    from ow_aim.gui.main_window import MainWindow


@dataclass
class AppContext:
    cfg: Config
    service: RecorderService
    bridge: ServiceBridge
    hotkey: GlobalHotkey
    window: Optional["MainWindow"] = None
    last_screenshot: Optional[QImage] = None
    hotkey_message: str = ""
    listeners: list[Callable[[], None]] = field(default_factory=list)

    def settings_changed(self) -> None:
        """Call after the user changes a setting: re-check OBS and refresh every page."""
        self.service.refresh()
        for fn in list(self.listeners):
            fn()
