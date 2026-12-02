"""Global hotkey via Windows RegisterHotKey.

This is the same mechanism Discord / GeForce Experience use: Windows tells us when the key
combination is pressed. No keyboard hook, no input monitoring, nothing injected anywhere.
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from typing import Optional

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication, QObject, Signal

WM_HOTKEY = 0x0312
MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN, MOD_NOREPEAT = 0x1, 0x2, 0x4, 0x8, 0x4000
HOTKEY_ID = 0x4F57  # arbitrary app-unique id

_NAMED_KEYS = {
    "INS": 0x2D, "INSERT": 0x2D, "DEL": 0x2E, "DELETE": 0x2E, "HOME": 0x24, "END": 0x23,
    "PGUP": 0x21, "PAGEUP": 0x21, "PGDOWN": 0x22, "PAGEDOWN": 0x22, "PAUSE": 0x13,
    "SCROLLLOCK": 0x91, "PRINT": 0x2C, "SPACE": 0x20, "TAB": 0x09, "BACKSPACE": 0x08,
    "LEFT": 0x25, "UP": 0x26, "RIGHT": 0x27, "DOWN": 0x28, "`": 0xC0, "-": 0xBD, "=": 0xBB,
    "[": 0xDB, "]": 0xDD, ";": 0xBA, "'": 0xDE, ",": 0xBC, ".": 0xBE, "/": 0xBF, "\\": 0xDC,
}
_MODS = {"CTRL": MOD_CONTROL, "CONTROL": MOD_CONTROL, "ALT": MOD_ALT, "SHIFT": MOD_SHIFT, "META": MOD_WIN, "WIN": MOD_WIN}


def parse_hotkey(text: str) -> tuple[int, int]:
    """'Ctrl+Shift+F9' -> (modifiers, virtual key). Raises ValueError if unsupported."""
    if not text:
        raise ValueError("empty hotkey")
    parts = [p.strip() for p in text.replace(" ", "").split("+") if p.strip()]
    if text.endswith("++"):
        parts.append("+")
    mods = 0
    key: Optional[int] = None
    for part in parts:
        up = part.upper()
        if up in _MODS:
            mods |= _MODS[up]
            continue
        if key is not None:
            raise ValueError(f"only one key allowed: {text}")
        if up.startswith("F") and up[1:].isdigit() and 1 <= int(up[1:]) <= 24:
            key = 0x70 + int(up[1:]) - 1
        elif len(up) == 1 and ("A" <= up <= "Z" or "0" <= up <= "9"):
            key = ord(up)
        elif up.startswith("NUM") and up[3:].isdigit() and len(up) == 4:
            key = 0x60 + int(up[3])
        elif up in _NAMED_KEYS:
            key = _NAMED_KEYS[up]
        else:
            raise ValueError(f"unsupported key: {part}")
    if key is None:
        raise ValueError("no key")
    return mods, key


class _Filter(QAbstractNativeEventFilter):
    def __init__(self, callback):
        super().__init__()
        self._callback = callback

    def nativeEventFilter(self, event_type, message):
        if event_type in (b"windows_generic_MSG", b"windows_dispatcher_MSG", "windows_generic_MSG", "windows_dispatcher_MSG"):
            try:
                msg = wintypes.MSG.from_address(int(message))
            except (TypeError, ValueError):
                return False, 0
            if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                self._callback()
                return True, 0
        return False, 0


class GlobalHotkey(QObject):
    activated = Signal()

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._registered = False
        self._filter = _Filter(self.activated.emit)
        app = QCoreApplication.instance()
        if app is not None:
            app.installNativeEventFilter(self._filter)
        self.current: Optional[str] = None

    def register(self, text: str) -> tuple[bool, str]:
        """Register (replacing any previous key). Returns (ok, message)."""
        self.unregister()
        if sys.platform != "win32":
            return False, "Windows에서만 지원돼요"
        try:
            mods, vk = parse_hotkey(text)
        except ValueError:
            return False, f"'{text}'는 단축키로 쓸 수 없어요"
        ok = bool(ctypes.windll.user32.RegisterHotKey(None, HOTKEY_ID, mods | MOD_NOREPEAT, vk))
        if not ok:
            return False, f"'{text}'는 다른 프로그램이 이미 쓰고 있어요"
        self._registered = True
        self.current = text
        return True, f"{text} 로 녹화 시작/중지"

    def unregister(self) -> None:
        if self._registered and sys.platform == "win32":
            ctypes.windll.user32.UnregisterHotKey(None, HOTKEY_ID)
        self._registered = False
        self.current = None
