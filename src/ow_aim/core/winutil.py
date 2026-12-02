"""Small Windows helpers (ctypes only, nothing touches the game)."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import uuid
from pathlib import Path

from ow_aim import APP_NAME

IS_WINDOWS = sys.platform == "win32"
CREATE_NO_WINDOW = 0x08000000


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, s: str) -> "_GUID":
        u = uuid.UUID(s)
        g = cls()
        g.Data1, g.Data2, g.Data3 = u.fields[0], u.fields[1], u.fields[2]
        rest = u.bytes[8:]
        for i in range(8):
            g.Data4[i] = rest[i]
        return g


FOLDERID_VIDEOS = "{18989B1D-99B5-455B-841C-AB7C74E4DDFC}"
FOLDERID_DOCUMENTS = "{FDD39AD0-238F-46AF-ADB4-6C85480369C7}"


def known_folder(folder_id: str, fallback: Path) -> Path:
    if not IS_WINDOWS:
        return fallback
    try:
        shell32 = ctypes.windll.shell32
        ole32 = ctypes.windll.ole32
        ptr = ctypes.c_wchar_p()
        guid = _GUID.from_str(folder_id)
        hr = shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(ptr))
        if hr != 0:
            return fallback
        try:
            return Path(ptr.value)
        finally:
            ole32.CoTaskMemFree(ptr)
    except Exception:
        return fallback


def videos_folder() -> Path:
    return known_folder(FOLDERID_VIDEOS, Path.home() / "Videos")


def documents_folder() -> Path:
    return known_folder(FOLDERID_DOCUMENTS, Path.home() / "Documents")


def overwatch_screenshot_folder() -> Path:
    base = documents_folder() / "Overwatch" / "ScreenShots"
    sub = base / "Overwatch"
    return sub if sub.exists() else base if base.exists() else documents_folder()


def app_data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    d = Path(base) / APP_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def is_process_running(image_name: str) -> bool:
    """True if a process with this exe name runs (uses tasklist; no handles opened)."""
    if not IS_WINDOWS:
        return False
    try:
        out = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {image_name}", "/NH", "/FO", "CSV"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=CREATE_NO_WINDOW,
        ).stdout
    except Exception:
        return False
    return image_name.lower() in out.lower()


def open_in_explorer(path: Path, select: bool = True) -> None:
    if not IS_WINDOWS:
        return
    path = Path(path)
    if select and path.exists() and path.is_file():
        subprocess.Popen(["explorer", "/select,", str(path)])
    else:
        target = path if path.is_dir() else path.parent
        target.mkdir(parents=True, exist_ok=True)
        os.startfile(str(target))  # type: ignore[attr-defined]
