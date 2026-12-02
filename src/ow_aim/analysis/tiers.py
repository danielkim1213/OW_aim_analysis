"""Rank-style grades (Bronze .. Champion) for the main aim numbers.

These are ESTIMATED ladders, not the game's real per-rank averages: no public source has per-rank
accuracy any more (Overbuff closed; Blizzard's hero statistics show only pick / win / ban rates).
Anchors used:
  - Soldier: 76 weapon accuracy: average ~35 %, top players ~45 % (old Overbuff summary on the
    Blizzard forums, "Heroes sorted by average accuracy").
  - Critical hits: average ~6 %, top ~9 % of hits (same source; matches the in-game "critical hit
    accuracy", which on our first match read 8 % against our 8.6 % headshots per hit).
The ladders spread these so that "average" lands around Platinum and "top" around Grandmaster.
When real data turns up (e.g. the player's own rank and in-game stats over many matches), only
LADDERS has to change.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

TIERS = [
    ("bronze", "브론즈"), ("silver", "실버"), ("gold", "골드"), ("platinum", "플래티넘"), ("emerald", "에메랄드"),
    ("diamond", "다이아몬드"), ("master", "마스터"), ("grandmaster", "그랜드마스터"), ("champion", "챔피언"),
]

# lower bounds of Silver .. Champion (8 numbers)
LADDERS = {
    "accuracy": [0.26, 0.30, 0.33, 0.36, 0.39, 0.42, 0.45, 0.48],
    "first_shot_accuracy": [0.26, 0.30, 0.33, 0.36, 0.39, 0.42, 0.45, 0.48],  # no spread on the first shot
    "headshot_ratio": [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.105],
}
# below this many samples a grade would mostly be luck
MIN_SAMPLES = {"accuracy": 100, "first_shot_accuracy": 20, "headshot_ratio": 50}
# weight in the overall grade
WEIGHTS = {"accuracy": 0.6, "headshot_ratio": 0.25, "first_shot_accuracy": 0.15}

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "tiers"


@dataclass
class Grade:
    metric: str
    value: float
    index: int  # 0 = Bronze .. 8 = Champion
    position: float  # index + share of the way to the next tier (for the overall grade)
    next_gap: Optional[float]  # how much more to reach the next tier (None at Champion)

    @property
    def key(self) -> str:
        return TIERS[self.index][0]

    @property
    def name(self) -> str:
        return TIERS[self.index][1]

    @property
    def next_name(self) -> Optional[str]:
        return TIERS[self.index + 1][1] if self.index + 1 < len(TIERS) else None


def grade(metric: str, value: Optional[float], samples: Optional[int] = None) -> Optional[Grade]:
    ladder = LADDERS.get(metric)
    if ladder is None or value is None:
        return None
    if samples is not None and samples < MIN_SAMPLES.get(metric, 0):
        return None
    idx = sum(1 for b in ladder if value >= b)
    lo = ladder[idx - 1] if idx > 0 else max(0.0, ladder[0] - (ladder[1] - ladder[0]))
    hi = ladder[idx] if idx < len(ladder) else None
    if hi is None:
        pos = float(idx)
    else:
        pos = idx + max(0.0, min(1.0, (value - lo) / (hi - lo))) if hi > lo else float(idx)
    return Grade(metric, value, idx, pos, None if hi is None else hi - value)


def overall(grades: list[Optional[Grade]]) -> Optional[Grade]:
    """Weighted mean of the tier positions of the graded numbers (accuracy counts most)."""
    gs = [g for g in grades if g is not None]
    if not gs or not any(g.metric == "accuracy" for g in gs):
        return None
    w = sum(WEIGHTS.get(g.metric, 0.0) for g in gs)
    pos = sum(WEIGHTS.get(g.metric, 0.0) * g.position for g in gs) / w
    idx = max(0, min(len(TIERS) - 1, int(pos)))
    return Grade("overall", pos, idx, pos, None)


@lru_cache(maxsize=None)
def emblem_data_uri(key: str) -> str:
    """The tier emblem as an inline image (the report is one self-contained file)."""
    p = ASSETS / f"{key}.png"
    if not p.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")
