"""Mouse sensitivity advice from the flicks (where the first correction after a flick goes).

Overwatch turns 0.0066 degrees per mouse count at sensitivity 1, so one full turn takes
360 / (sensitivity * 0.0066 * DPI) inches.

How people move: a quick aimed movement normally stops a little SHORT of the target and a small
second push finishes it (stopping short is cheaper than overshooting and coming back). So most
corrections going on in the same direction is the normal pattern. Signs worth acting on:
  - corrections mostly going BACK (flicks fly past the target): sensitivity likely too high;
  - almost never going back AND the corrections are large compared with the flick: the arm runs
    out of room / too slow -> sensitivity likely too low.
The advice is a 5-10 % step to try for a few matches, never a jump; the app never touches the
game's settings.
"""

from __future__ import annotations

from typing import Optional

YAW_DEG_PER_COUNT = 0.0066
MIN_CORRECTED = 30  # flicks with a measurable correction needed before giving advice


def cm_per_360(sens: float, dpi: float) -> Optional[float]:
    if not sens or not dpi or sens <= 0 or dpi <= 0:
        return None
    return 360.0 / (sens * YAW_DEG_PER_COUNT * dpi) * 2.54


def advise(summary: dict, sens: Optional[float] = None, dpi: Optional[float] = None) -> dict:
    """{verdict: lower|raise|keep|unknown, change (fraction), title, text, cm360, edpi, suggested}"""
    share = summary.get("flick_overshoot_share")
    n = int(summary.get("flick_corrected") or 0)
    corr = summary.get("flick_correction_median")
    amp = summary.get("flick_amplitude_median")
    rel = (corr / amp) if corr and amp else None
    cm = cm_per_360(sens or 0, dpi or 0)
    out = {"cm360": cm, "edpi": (sens * dpi) if sens and dpi else None, "overshoot_share": share,
           "corrected": n, "relative_correction": rel, "suggested": None, "change": 0.0}
    if share is None or n < MIN_CORRECTED:
        out.update(verdict="unknown", title="아직 판단하기 일러요",
                   text=f"플릭 뒤 보정이 {n}번 잡혔어요. {MIN_CORRECTED}번 이상 쌓이면 감도를 추천해 드려요.")
        return out
    pct = round(share * 100)
    if share >= 0.55:
        change = -0.10 if share >= 0.65 else -0.05
        out.update(verdict="lower", change=change, title=f"감도를 {abs(change) * 100:.0f}% 낮춰 보세요",
                   text=f"플릭 뒤 보정의 {pct}%가 반대 방향이에요. 목표를 지나쳤다가 되돌아오는 일이 많다는 뜻이라 "
                        "감도가 조금 높을 수 있어요.")
    elif share <= 0.2 and rel is not None and rel >= 0.15:
        out.update(verdict="raise", change=0.05, title="감도를 5% 올려 보세요",
                   text=f"플릭이 거의 항상 모자라고(되돌아오는 보정 {pct}%), 모자란 만큼이 플릭 크기의 "
                        f"{rel * 100:.0f}%나 돼요. 팔이 끝까지 못 가는 느낌이면 감도가 조금 낮을 수 있어요.")
    else:
        out.update(verdict="keep", title="지금 감도가 잘 맞아 보여요",
                   text=f"플릭 뒤 보정 중 되돌아오는 건 {pct}%이고, 보정 크기는 플릭의 "
                        f"{(rel or 0) * 100:.0f}% 정도예요. 조금 모자라게 멈추고 살짝 더 미는 건 정상적인 움직임이에요.")
    if sens and out["change"]:
        out["suggested"] = round(sens * (1 + out["change"]), 2)
    return out
