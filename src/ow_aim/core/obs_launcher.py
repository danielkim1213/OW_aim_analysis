"""Find, configure and launch OBS so the user never has to open OBS menus.

- obs-websocket settings live in %APPDATA%\\obs-studio\\plugin_config\\obs-websocket\\config.json.
  We enable the server and set a random password there (only while OBS is closed, since OBS
  keeps its own copy in memory), then read the password back from the same file to connect.
- On hybrid-GPU laptops OBS must run on the discrete GPU or game capture is black and NVENC
  is unavailable. Windows stores that choice per exe under HKCU (same as Settings > Graphics).
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ow_aim.core import winutil

OBS_EXE_NAME = "obs64.exe"
GPU_PREF_KEY = r"Software\Microsoft\DirectX\UserGpuPreferences"
GPU_PREF_HIGH = "GpuPreference=2;"


def obs_config_dir() -> Path:
    appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(appdata) / "obs-studio"


def websocket_config_path() -> Path:
    return obs_config_dir() / "plugin_config" / "obs-websocket" / "config.json"


def profiles_dir() -> Path:
    return obs_config_dir() / "basic" / "profiles"


def find_obs_exe() -> Optional[Path]:
    candidates: list[Path] = []
    if sys.platform == "win32":
        import winreg

        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
                try:
                    with winreg.OpenKey(hive, r"SOFTWARE\OBS Studio", 0, winreg.KEY_READ | view) as k:
                        val, _ = winreg.QueryValueEx(k, "")
                        if val:
                            candidates.append(Path(val) / "bin" / "64bit" / OBS_EXE_NAME)
                except OSError:
                    pass
    for env in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        base = os.environ.get(env)
        if base:
            candidates.append(Path(base) / "obs-studio" / "bin" / "64bit" / OBS_EXE_NAME)
    for c in candidates:
        if c.exists():
            return c
    return None


def obs_version(exe: Path) -> Optional[str]:
    """File version of obs64.exe (e.g. '33.0.3'), read from the version resource."""
    if sys.platform != "win32":
        return None
    import ctypes

    ver = ctypes.windll.version
    size = ver.GetFileVersionInfoSizeW(str(exe), None)
    if not size:
        return None
    buf = ctypes.create_string_buffer(size)
    if not ver.GetFileVersionInfoW(str(exe), 0, size, buf):
        return None
    ptr = ctypes.c_void_p()
    length = ctypes.c_uint()
    if not ver.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(length)):
        return None

    class VS_FIXEDFILEINFO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint32) for n in (
            "sig", "struc", "ms", "ls", "pms", "pls", "mask", "flags", "os", "type", "sub", "dms", "dls")]

    info = ctypes.cast(ptr, ctypes.POINTER(VS_FIXEDFILEINFO)).contents
    return f"{info.ms >> 16}.{info.ms & 0xFFFF}.{info.ls >> 16}"


def is_obs_running() -> bool:
    return winutil.is_process_running(OBS_EXE_NAME)


@dataclass
class WebsocketConfig:
    enabled: bool
    port: int
    auth_required: bool
    password: str
    exists: bool

    @property
    def usable(self) -> bool:
        return self.enabled and (not self.auth_required or bool(self.password))


def read_websocket_config(path: Optional[Path] = None) -> WebsocketConfig:
    path = path or websocket_config_path()
    if not path.exists():
        return WebsocketConfig(False, 4455, True, "", False)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return WebsocketConfig(False, 4455, True, "", True)
    return WebsocketConfig(
        enabled=bool(data.get("server_enabled", False)),
        port=int(data.get("server_port", 4455)),
        auth_required=bool(data.get("auth_required", True)),
        password=str(data.get("server_password", "")),
        exists=True,
    )


def write_websocket_config(port: int = 4455, path: Optional[Path] = None) -> WebsocketConfig:
    """Enable obs-websocket with a fresh random password. Call only while OBS is closed."""
    path = path or websocket_config_path()
    data: dict = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
    password = data.get("server_password") or secrets.token_urlsafe(18)
    data.update(
        {
            "server_enabled": True,
            "server_port": port,
            "auth_required": True,
            "server_password": password,
            "first_load": False,
            "alerts_enabled": data.get("alerts_enabled", False),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=4), encoding="utf-8")
    os.replace(tmp, path)
    return read_websocket_config(path)


def _set_ini_value(path: Path, section: str, key: str, value: str) -> None:
    """Minimal in-place ini edit that keeps OBS's formatting (BOM, key case, order)."""
    lines: list[str] = []
    if path.exists():
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    out: list[str] = []
    in_section = False
    found_section = False
    done = False
    for line in lines:
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            if in_section and not done:
                out.append(f"{key}={value}")
                done = True
            in_section = s[1:-1] == section
            found_section = found_section or in_section
        elif in_section and s.split("=", 1)[0] == key:
            out.append(f"{key}={value}")
            done = True
            continue
        out.append(line)
    if not done:
        if not found_section:
            out.append(f"[{section}]")
        out.append(f"{key}={value}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\ufeff" + "\n".join(out) + "\n", encoding="utf-8")


def prepare_obs_first_run() -> None:
    """Skip OBS's first-run auto-configuration wizard.

    On a fresh install OBS opens a modal wizard that silently blocks recording requests.
    Our profile replaces what that wizard would configure. Only call while OBS is closed.
    """
    base = obs_config_dir()
    for name in ("user.ini", "global.ini"):  # OBS 31+ uses user.ini; older versions global.ini
        path = base / name
        if name == "global.ini" and not path.exists():
            continue
        try:
            _set_ini_value(path, "General", "FirstRun", "false")
        except OSError:
            pass


def launch_obs(exe: Path, minimized: bool = True) -> subprocess.Popen:
    # --disable-shutdown-check: no "launch in safe mode?" prompt after an unclean exit,
    # which would otherwise block OBS from starting while we wait for it
    args = [str(exe), "--disable-shutdown-check"]
    if minimized:
        args.append("--minimize-to-tray")
    # OBS must start with its own folder as working directory to find its data files
    return subprocess.Popen(args, cwd=str(exe.parent), close_fds=True)


def show_obs_window() -> bool:
    """Bring OBS's windows (incl. any dialog waiting for an answer) to the front."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    out = subprocess.run(
        ["tasklist", "/FI", f"IMAGENAME eq {OBS_EXE_NAME}", "/FO", "CSV", "/NH"],
        capture_output=True, text=True, creationflags=winutil.CREATE_NO_WINDOW,
    ).stdout
    try:
        pid = int(out.split(",")[1].strip('"'))
    except (IndexError, ValueError):
        return False
    user32 = ctypes.windll.user32
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _l):
        p = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(p))
        if p.value == pid and user32.GetWindowTextLengthW(hwnd) > 0:
            buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, buf, 256)
            if buf.value.startswith("OBS ") or user32.IsWindowVisible(hwnd):
                found.append(hwnd)
        return True

    user32.EnumWindows(cb, 0)
    for hwnd in found:
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
    return bool(found)


# ---- GPU preference (hybrid laptops) -----------------------------------------
def get_gpu_preference(exe: Path) -> Optional[str]:
    if sys.platform != "win32":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, GPU_PREF_KEY) as k:
            val, _ = winreg.QueryValueEx(k, str(exe))
            return str(val)
    except OSError:
        return None


def is_high_performance(exe: Path) -> bool:
    pref = get_gpu_preference(exe) or ""
    return "GpuPreference=2" in pref


def set_high_performance_gpu(exe: Path) -> None:
    if sys.platform != "win32":
        return
    import winreg

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, GPU_PREF_KEY) as k:
        winreg.SetValueEx(k, str(exe), 0, winreg.REG_SZ, GPU_PREF_HIGH)


def clear_gpu_preference(exe: Path) -> None:
    """Remove the per-app GPU choice (back to Windows default)."""
    if sys.platform != "win32":
        return
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, GPU_PREF_KEY, 0, winreg.KEY_SET_VALUE) as k:
            winreg.DeleteValue(k, str(exe))
    except OSError:
        pass


def find_profile_dir(profile_name: str) -> Optional[Path]:
    """Locate the folder of an OBS profile by the Name= in its basic.ini."""
    base = profiles_dir()
    if not base.exists():
        return None
    for d in base.iterdir():
        ini = d / "basic.ini"
        if not ini.exists():
            continue
        try:
            text = ini.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        in_general = False
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("["):
                in_general = s.lower() == "[general]"
            elif in_general and s.startswith("Name="):
                if s[5:] == profile_name:
                    return d
                break
    return None
