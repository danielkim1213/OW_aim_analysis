"""<video>.meta.json: what the analyzer needs to interpret a recording.

Written next to the video when recording stops. The analyzer trusts this file over the defaults.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

SCHEMA_VERSION = 1


def meta_path_for(video: Path | str) -> Path:
    v = Path(video)
    return v.with_name(v.stem + ".meta.json")


@dataclass(frozen=True)
class StatsSnapshot:
    render_skipped: int
    render_total: int
    output_skipped: int
    output_total: int

    @classmethod
    def from_obs(cls, stats: dict) -> "StatsSnapshot":
        return cls(
            render_skipped=int(stats.get("renderSkippedFrames", 0)),
            render_total=int(stats.get("renderTotalFrames", 0)),
            output_skipped=int(stats.get("outputSkippedFrames", 0)),
            output_total=int(stats.get("outputTotalFrames", 0)),
        )

    def to_dict(self) -> dict:
        return {
            "render_skipped": self.render_skipped,
            "render_total": self.render_total,
            "output_skipped": self.output_skipped,
            "output_total": self.output_total,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StatsSnapshot":
        return cls(**{k: int(d.get(k, 0)) for k in ("render_skipped", "render_total", "output_skipped", "output_total")})


def _ratio(a: int, b: int) -> float:
    return a / b if b > 0 else 0.0


def stats_delta(start: StatsSnapshot, end: StatsSnapshot) -> dict:
    """Frame stats for one recording = difference of OBS's cumulative counters.

    render_lagged  : frames OBS failed to render in time (rendering lag)
    encode_skipped : frames skipped because the encoder couldn't keep up (encoding lag)
    Both show up in the file as duplicated previous frames.
    """
    render_lagged = max(0, end.render_skipped - start.render_skipped)
    render_total = max(0, end.render_total - start.render_total)
    encode_skipped = max(0, end.output_skipped - start.output_skipped)
    output_total = max(0, end.output_total - start.output_total)
    render_ratio = _ratio(render_lagged, render_total)
    encode_ratio = _ratio(encode_skipped, output_total)
    return {
        "render_lagged": render_lagged,
        "render_total": render_total,
        "encode_skipped": encode_skipped,
        "output_total": output_total,
        "render_lag_ratio": round(render_ratio, 6),
        "encode_skip_ratio": round(encode_ratio, 6),
        "drop_ratio": round(min(1.0, render_ratio + encode_ratio), 6),
    }


def build_meta(
    video_file: Path | str,
    started_at: str,
    ended_at: str,
    duration_s: Optional[float],
    applied: dict,
    video_settings: dict,
    obs_version: dict,
    stats: dict,
    stats_partial: bool = False,
) -> dict:
    layout = applied["layout"]
    fps_num = int(video_settings.get("fpsNumerator") or applied["fps"][0])
    fps_den = int(video_settings.get("fpsDenominator") or applied["fps"][1])
    actual_frame = [int(video_settings.get("outputWidth", 0)), int(video_settings.get("outputHeight", 0))]
    warnings = []
    if actual_frame != list(layout["frame_size"]):
        warnings.append("layout_mismatch")
    if stats_partial:
        warnings.append("stats_partial")
    return {
        "schema_version": SCHEMA_VERSION,
        "video_file": Path(video_file).name,
        "started_at": started_at,
        "ended_at": ended_at,
        "duration_s": round(duration_s, 3) if duration_s is not None else None,
        "original_resolution": layout["original_resolution"],
        "fov_horizontal": layout["fov_horizontal"],
        "focal_px": layout["focal_px"],
        "fps": {"numerator": fps_num, "denominator": fps_den, "value": round(fps_num / fps_den, 6)},
        "display_refresh_hz": (
            round(applied["display_refresh"][0] / applied["display_refresh"][1], 6)
            if applied.get("display_refresh")
            else None
        ),
        "layout": {"frame_size": layout["frame_size"], "regions": layout["regions"]},
        "frame_size_actual": actual_frame,
        "capture": applied.get("capture"),
        "encoder": applied.get("encoder"),
        "obs": {
            "version": obs_version.get("obsVersion"),
            "websocket_version": obs_version.get("obsWebSocketVersion"),
        },
        "obs_stats": stats,
        "warnings": warnings,
    }


def write_meta(video_file: Path | str, meta: dict) -> Path:
    path = meta_path_for(video_file)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_meta(video_file: Path | str) -> Optional[dict]:
    path = meta_path_for(video_file)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
