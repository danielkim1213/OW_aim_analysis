"""Monitor list with exact (rational) refresh rates via Windows QueryDisplayConfig.

EnumDisplaySettings only reports integer Hz (e.g. 239 for 239.76 Hz). The recording frame rate
should match the real refresh rate, so we read the signal's vSync frequency as a fraction.
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional

QDC_ONLY_ACTIVE_PATHS = 0x2
DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME = 1
DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME = 2
DISPLAYCONFIG_MODE_INFO_TYPE_SOURCE = 1
DISPLAYCONFIG_MODE_INFO_TYPE_TARGET = 2
DISPLAYCONFIG_PATH_MODE_IDX_INVALID = 0xFFFFFFFF


class LUID(ctypes.Structure):
    _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]


class DISPLAYCONFIG_RATIONAL(ctypes.Structure):
    _fields_ = [("Numerator", ctypes.c_uint32), ("Denominator", ctypes.c_uint32)]


class DISPLAYCONFIG_PATH_SOURCE_INFO(ctypes.Structure):
    _fields_ = [
        ("adapterId", LUID),
        ("id", ctypes.c_uint32),
        ("modeInfoIdx", ctypes.c_uint32),
        ("statusFlags", ctypes.c_uint32),
    ]


class DISPLAYCONFIG_PATH_TARGET_INFO(ctypes.Structure):
    _fields_ = [
        ("adapterId", LUID),
        ("id", ctypes.c_uint32),
        ("modeInfoIdx", ctypes.c_uint32),
        ("outputTechnology", ctypes.c_uint32),
        ("rotation", ctypes.c_uint32),
        ("scaling", ctypes.c_uint32),
        ("refreshRate", DISPLAYCONFIG_RATIONAL),
        ("scanLineOrdering", ctypes.c_uint32),
        ("targetAvailable", wintypes.BOOL),
        ("statusFlags", ctypes.c_uint32),
    ]


class DISPLAYCONFIG_PATH_INFO(ctypes.Structure):
    _fields_ = [
        ("sourceInfo", DISPLAYCONFIG_PATH_SOURCE_INFO),
        ("targetInfo", DISPLAYCONFIG_PATH_TARGET_INFO),
        ("flags", ctypes.c_uint32),
    ]


class DISPLAYCONFIG_2DREGION(ctypes.Structure):
    _fields_ = [("cx", ctypes.c_uint32), ("cy", ctypes.c_uint32)]


class DISPLAYCONFIG_VIDEO_SIGNAL_INFO(ctypes.Structure):
    _fields_ = [
        ("pixelRate", ctypes.c_uint64),
        ("hSyncFreq", DISPLAYCONFIG_RATIONAL),
        ("vSyncFreq", DISPLAYCONFIG_RATIONAL),
        ("activeSize", DISPLAYCONFIG_2DREGION),
        ("totalSize", DISPLAYCONFIG_2DREGION),
        ("videoStandard", ctypes.c_uint32),
        ("scanLineOrdering", ctypes.c_uint32),
    ]


class DISPLAYCONFIG_TARGET_MODE(ctypes.Structure):
    _fields_ = [("targetVideoSignalInfo", DISPLAYCONFIG_VIDEO_SIGNAL_INFO)]


class POINTL(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class DISPLAYCONFIG_SOURCE_MODE(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("pixelFormat", ctypes.c_uint32),
        ("position", POINTL),
    ]


class RECTL(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG), ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


class DISPLAYCONFIG_DESKTOP_IMAGE_INFO(ctypes.Structure):
    _fields_ = [("PathSourceSize", POINTL), ("DesktopImageRegion", RECTL), ("DesktopImageClip", RECTL)]


class _ModeUnion(ctypes.Union):
    _fields_ = [
        ("targetMode", DISPLAYCONFIG_TARGET_MODE),
        ("sourceMode", DISPLAYCONFIG_SOURCE_MODE),
        ("desktopImageInfo", DISPLAYCONFIG_DESKTOP_IMAGE_INFO),
    ]


class DISPLAYCONFIG_MODE_INFO(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("infoType", ctypes.c_uint32),
        ("id", ctypes.c_uint32),
        ("adapterId", LUID),
        ("u", _ModeUnion),
    ]


class DISPLAYCONFIG_DEVICE_INFO_HEADER(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("adapterId", LUID),
        ("id", ctypes.c_uint32),
    ]


class DISPLAYCONFIG_SOURCE_DEVICE_NAME(ctypes.Structure):
    _fields_ = [("header", DISPLAYCONFIG_DEVICE_INFO_HEADER), ("viewGdiDeviceName", wintypes.WCHAR * 32)]


class DISPLAYCONFIG_TARGET_DEVICE_NAME(ctypes.Structure):
    _fields_ = [
        ("header", DISPLAYCONFIG_DEVICE_INFO_HEADER),
        ("flags", ctypes.c_uint32),
        ("outputTechnology", ctypes.c_uint32),
        ("edidManufactureId", ctypes.c_uint16),
        ("edidProductCodeId", ctypes.c_uint16),
        ("connectorInstance", ctypes.c_uint32),
        ("monitorFriendlyDeviceName", wintypes.WCHAR * 64),
        ("monitorDevicePath", wintypes.WCHAR * 128),
    ]


@dataclass(frozen=True)
class Monitor:
    device: str  # GDI name, e.g. \\.\DISPLAY1 (stable id we store in settings)
    name: str  # friendly name, e.g. "VG27AQ"
    width: int
    height: int
    x: int
    y: int
    refresh_num: int
    refresh_den: int

    @property
    def refresh(self) -> Fraction:
        return Fraction(self.refresh_num, self.refresh_den)

    @property
    def refresh_hz(self) -> float:
        return self.refresh_num / self.refresh_den

    @property
    def primary(self) -> bool:
        return self.x == 0 and self.y == 0

    @property
    def resolution(self) -> tuple[int, int]:
        return (self.width, self.height)

    def label(self) -> str:
        star = " (주 모니터)" if self.primary else ""
        return f"{self.name or self.device} — {self.width}×{self.height} · {format_hz(self.refresh_hz)}{star}"

    def to_dict(self) -> dict:
        return {
            "device": self.device,
            "name": self.name,
            "resolution": [self.width, self.height],
            "refresh": [self.refresh_num, self.refresh_den],
        }


def format_hz(hz: float) -> str:
    return f"{hz:.0f}Hz" if abs(hz - round(hz)) < 0.005 else f"{hz:.2f}Hz"


def normalize_rate(num: int, den: int, max_den: int = 1001) -> Fraction:
    """Turn a raw signal rate (e.g. 56522000/235744 = 239.76008 Hz) into a clean fraction for OBS.

    Snaps to N or N*1000/1001 (the usual "x.xx Hz" family) when within 0.01%, otherwise
    uses the closest fraction with a small denominator.
    """
    if num <= 0 or den <= 0:
        raise ValueError("invalid rate")
    raw = Fraction(num, den)
    hz = float(raw)
    candidates = [Fraction(round(hz)), Fraction(round(hz * 1001 / 1000) * 1000, 1001)]
    best = min(candidates, key=lambda c: abs(float(c) - hz))
    if best > 0 and abs(float(best) - hz) / hz < 1e-4:
        return best
    return raw.limit_denominator(max_den)


def list_monitors() -> list[Monitor]:
    if sys.platform != "win32":
        return []
    user32 = ctypes.windll.user32
    n_paths = ctypes.c_uint32()
    n_modes = ctypes.c_uint32()
    for _ in range(3):
        rc = user32.GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, ctypes.byref(n_paths), ctypes.byref(n_modes))
        if rc != 0:
            return []
        paths = (DISPLAYCONFIG_PATH_INFO * n_paths.value)()
        modes = (DISPLAYCONFIG_MODE_INFO * n_modes.value)()
        rc = user32.QueryDisplayConfig(
            QDC_ONLY_ACTIVE_PATHS, ctypes.byref(n_paths), paths, ctypes.byref(n_modes), modes, None
        )
        if rc == 0:
            break
        if rc != 122:  # ERROR_INSUFFICIENT_BUFFER -> topology changed, retry
            return []
    else:
        return []

    monitors: list[Monitor] = []
    for i in range(n_paths.value):
        p = paths[i]
        src_idx = p.sourceInfo.modeInfoIdx
        if src_idx == DISPLAYCONFIG_PATH_MODE_IDX_INVALID or src_idx >= n_modes.value:
            continue
        sm = modes[src_idx]
        if sm.infoType != DISPLAYCONFIG_MODE_INFO_TYPE_SOURCE:
            continue
        src = sm.sourceMode

        rate_num, rate_den = p.targetInfo.refreshRate.Numerator, p.targetInfo.refreshRate.Denominator
        tgt_idx = p.targetInfo.modeInfoIdx
        if tgt_idx != DISPLAYCONFIG_PATH_MODE_IDX_INVALID and tgt_idx < n_modes.value:
            tm = modes[tgt_idx]
            if tm.infoType == DISPLAYCONFIG_MODE_INFO_TYPE_TARGET:
                v = tm.targetMode.targetVideoSignalInfo.vSyncFreq
                if v.Numerator and v.Denominator:
                    rate_num, rate_den = v.Numerator, v.Denominator
        try:
            rate = normalize_rate(rate_num, rate_den)
        except ValueError:
            rate = Fraction(60)

        src_name = DISPLAYCONFIG_SOURCE_DEVICE_NAME()
        src_name.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME
        src_name.header.size = ctypes.sizeof(src_name)
        src_name.header.adapterId = p.sourceInfo.adapterId
        src_name.header.id = p.sourceInfo.id
        device = src_name.viewGdiDeviceName if user32.DisplayConfigGetDeviceInfo(ctypes.byref(src_name)) == 0 else ""

        tgt_name = DISPLAYCONFIG_TARGET_DEVICE_NAME()
        tgt_name.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME
        tgt_name.header.size = ctypes.sizeof(tgt_name)
        tgt_name.header.adapterId = p.targetInfo.adapterId
        tgt_name.header.id = p.targetInfo.id
        friendly = (
            tgt_name.monitorFriendlyDeviceName if user32.DisplayConfigGetDeviceInfo(ctypes.byref(tgt_name)) == 0 else ""
        )
        if not friendly and p.targetInfo.outputTechnology in (0x80000000, 11, 6):  # internal / eDP / LVDS
            friendly = "노트북 내장 화면"

        monitors.append(
            Monitor(
                device=device or f"DISPLAY#{i}",
                name=friendly,
                width=int(src.width),
                height=int(src.height),
                x=int(src.position.x),
                y=int(src.position.y),
                refresh_num=rate.numerator,
                refresh_den=rate.denominator,
            )
        )
    # one entry per source (cloned displays share a source)
    seen: dict[str, Monitor] = {}
    for m in monitors:
        seen.setdefault(m.device, m)
    return list(seen.values())


def pick_default_monitor(monitors: list[Monitor]) -> Optional[Monitor]:
    """Highest refresh rate wins (gaming monitor); ties -> primary, then larger screen."""
    if not monitors:
        return None
    return max(monitors, key=lambda m: (round(m.refresh_hz), m.primary, m.width * m.height))


def find_monitor(monitors: list[Monitor], device: Optional[str]) -> Optional[Monitor]:
    if device:
        for m in monitors:
            if m.device == device:
                return m
    return None
