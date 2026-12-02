"""Short start/stop chimes so you know the state while in game (generated once, played async)."""

from __future__ import annotations

import io
import math
import struct
import sys
import wave
from pathlib import Path

from ow_aim.core import winutil

RATE = 44100


def _tone(freqs: list[tuple[float, float]], volume: float = 0.35) -> bytes:
    frames = bytearray()
    for freq, dur in freqs:
        n = int(RATE * dur)
        for i in range(n):
            t = i / RATE
            env = min(1.0, i / (RATE * 0.008)) * min(1.0, (n - i) / (RATE * 0.04))
            v = volume * env * (math.sin(2 * math.pi * freq * t) + 0.25 * math.sin(4 * math.pi * freq * t)) / 1.25
            frames += struct.pack("<h", int(max(-1, min(1, v)) * 32767))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(frames))
    return buf.getvalue()


SOUNDS = {
    "start": [(660, 0.09), (990, 0.14)],
    "stop": [(880, 0.09), (587, 0.16)],
    "error": [(330, 0.12), (262, 0.2)],
}


def _sound_file(name: str) -> Path:
    d = winutil.app_data_dir() / "sounds"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.wav"
    if not p.exists():
        p.write_bytes(_tone(SOUNDS[name]))
    return p


def play(name: str) -> None:
    if sys.platform != "win32" or name not in SOUNDS:
        return
    import winsound

    try:
        winsound.PlaySound(str(_sound_file(name)), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
    except RuntimeError:
        pass
