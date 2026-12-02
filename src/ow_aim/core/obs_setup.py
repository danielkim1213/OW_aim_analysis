"""Configure OBS for analysis recordings (idempotent).

Result in OBS:
  profile  OW_aim_analysis : Advanced output, mkv, NVENC HEVC CQP, canvas = composite frame, fps = monitor refresh
  scene    OW_aim_analysis : one capture input shown twice (scene items), each cropped to a region
                             and placed where the layout says (main on top, ammo below on the right)
"""

from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional, Sequence

from ow_aim.core import obs_launcher
from ow_aim.core.config import Config
from ow_aim.core.layout import Layout, Rect, compute_layout, obs_crop, resolution_key
from ow_aim.core.obs_client import ObsClient, ObsRequestError

log = logging.getLogger(__name__)

SETUP_VERSION = 1
TEMP_PROFILE = "OW_aim_temp"

ENCODERS = {
    "obs_nvenc_hevc_tex": "NVIDIA NVENC HEVC (H.265) — 권장",
    "obs_nvenc_h264_tex": "NVIDIA NVENC H.264",
    "obs_x264": "x264 (CPU, 느림)",
}

CAPTURE_METHODS = {
    "game_capture": "게임 캡처 (OBS 표준, 가장 가벼움)",
    "window_capture": "창 캡처 (게임에 아무것도 붙이지 않음)",
}


class NeedsAction(Exception):
    """Something only the user can resolve; `code` tells the UI which fix to offer."""

    def __init__(self, code: str, message: str, **extra):
        super().__init__(message)
        self.code = code
        self.message = message
        self.extra = extra


@dataclass
class DesiredSetup:
    resolution: tuple[int, int]
    fps: Fraction
    display_refresh: Optional[Fraction]
    layout: Layout
    capture_method: str
    capture_window: str
    encoder: str
    cqp: int
    preset: str
    record_dir: Path
    filename_format: str
    profile: str
    scene: str
    input_name: str

    def signature(self) -> dict:
        return {
            "version": SETUP_VERSION,
            "resolution": list(self.resolution),
            "fps": [self.fps.numerator, self.fps.denominator],
            "layout": self.layout.to_dict(),
            "capture": {"method": self.capture_method, "window": self.capture_window},
            "encoder": {"id": self.encoder, "cqp": self.cqp, "preset": self.preset},
            "record_dir": str(self.record_dir),
            "filename_format": self.filename_format,
            "profile": self.profile,
            "scene": self.scene,
            "input_name": self.input_name,
        }


def build_desired(cfg: Config, resolution: Sequence[int], display_refresh: Optional[Fraction]) -> DesiredSetup:
    res = (int(resolution[0]), int(resolution[1]))
    ammo = cfg.ammo_for(res)
    if ammo is None:
        raise NeedsAction(
            "ammo",
            f"{res[0]}×{res[1]} 해상도의 탄창 영역을 아직 지정하지 않았어요.",
            resolution=res,
        )
    ref = cfg.get("layout.reference_main") or {}
    layout = compute_layout(
        res,
        ammo,
        fov_h_deg=float(cfg.get("layout.fov_horizontal", 103)),
        ammo_margin=int(cfg.get("layout.ammo_margin", 0)),
        ref_resolution=tuple(ref.get("resolution", (1920, 1080))),
        ref_size=tuple(ref.get("size", (1000, 640))),
    )
    fps_cfg = cfg.get("record.fps", "auto")
    if fps_cfg in (None, "auto"):
        fps = display_refresh or Fraction(60)
    else:
        fps = Fraction(str(fps_cfg)).limit_denominator(1001)
    return DesiredSetup(
        resolution=res,
        fps=fps,
        display_refresh=display_refresh,
        layout=layout,
        capture_method=cfg.get("obs.capture.method", "game_capture"),
        capture_window=cfg.get("obs.capture.window"),
        encoder=cfg.get("record.encoder", "obs_nvenc_hevc_tex"),
        cqp=int(cfg.get("record.cqp", 24)),
        preset=str(cfg.get("record.preset", "p5")),
        record_dir=cfg.record_directory(),
        filename_format=cfg.get("record.filename_format", "OW_%CCYY-%MM-%DD_%hh-%mm-%ss"),
        profile=cfg.get("obs.profile", "OW_aim_analysis"),
        scene=cfg.get("obs.scene", "OW_aim_analysis"),
        input_name=cfg.get("obs.input_name", "OW_aim_capture"),
    )


# ---------------------------------------------------------------------------
def encoder_settings(encoder: str, cqp: int, preset: str) -> dict:
    if "nvenc" in encoder:
        return {"rate_control": "CQP", "cqp": int(cqp), "preset2": preset}
    if "x264" in encoder:
        return {"rate_control": "CRF", "crf": int(cqp), "preset": "veryfast"}
    return {}


def input_kind(method: str) -> str:
    return "window_capture" if method == "window_capture" else "game_capture"


def input_settings(method: str, window: str) -> dict:
    if method == "window_capture":
        # method 2 = Windows Graphics Capture, priority 2 = match by executable
        return {"window": window, "method": 2, "priority": 2, "cursor": False, "client_area": True}
    return {
        "capture_mode": "window",
        "window": window,
        "priority": 2,
        "capture_cursor": False,
        "allow_transparency": False,
        "capture_overlays": False,
    }


def _ensure_profile(client: ObsClient, name: str) -> None:
    r = client.call("GetProfileList")
    if name not in r.get("profiles", []):
        client.call("CreateProfile", {"profileName": name})  # also switches to it
    elif r.get("currentProfileName") != name:
        client.call("SetCurrentProfile", {"profileName": name})


def _reload_profile(client: ObsClient, name: str) -> None:
    """Switch away and back so OBS rebuilds its outputs from the profile files."""
    profiles = client.call("GetProfileList").get("profiles", [])
    others = [p for p in profiles if p != name]
    temp = False
    if others:
        client.call("SetCurrentProfile", {"profileName": others[0]})
    else:
        client.call("CreateProfile", {"profileName": TEMP_PROFILE})
        temp = True
    client.call("SetCurrentProfile", {"profileName": name})
    if temp:
        try:
            client.call("RemoveProfile", {"profileName": TEMP_PROFILE})
        except ObsRequestError:
            log.warning("could not remove temp profile")


def _ensure_scene(client: ObsClient, scene: str) -> None:
    scenes = client.call("GetSceneList").get("scenes", [])
    if not any(s.get("sceneName") == scene for s in scenes):
        client.call("CreateScene", {"sceneName": scene})
    client.call("SetCurrentProgramScene", {"sceneName": scene})


def ensure_capture_input(client: ObsClient, scene: str, name: str, method: str, window: str) -> list[int]:
    """Create/update the capture input and return its two scene item ids [main, ammo]."""
    _ensure_scene(client, scene)
    kind = input_kind(method)
    settings = input_settings(method, window)
    inputs = client.call("GetInputList").get("inputs", [])
    existing = next((i for i in inputs if i.get("inputName") == name), None)
    if existing is not None:
        existing_kind = existing.get("unversionedInputKind") or existing.get("inputKind")
        if existing_kind != kind:
            client.call("RemoveInput", {"inputName": name})
            existing = None
    if existing is None:
        client.call(
            "CreateInput",
            {"sceneName": scene, "inputName": name, "inputKind": kind, "inputSettings": settings, "sceneItemEnabled": True},
        )
    else:
        client.call("SetInputSettings", {"inputName": name, "inputSettings": settings, "overlay": True})

    items = client.call("GetSceneItemList", {"sceneName": scene}).get("sceneItems", [])
    ours = sorted(int(i["sceneItemId"]) for i in items if i.get("sourceName") == name)
    while len(ours) < 2:
        r = client.call("CreateSceneItem", {"sceneName": scene, "sourceName": name, "sceneItemEnabled": True})
        ours.append(int(r["sceneItemId"]))
    for extra in ours[2:]:
        client.call("RemoveSceneItem", {"sceneName": scene, "sceneItemId": extra})
    return ours[:2]


def _place_item(client: ObsClient, scene: str, item_id: int, source: Rect, frame: Rect, resolution) -> None:
    transform = {
        "positionX": float(frame.x),
        "positionY": float(frame.y),
        "rotation": 0.0,
        "scaleX": 1.0,
        "scaleY": 1.0,
        "alignment": 5,  # top-left
        "boundsType": "OBS_BOUNDS_NONE",
        **obs_crop(source, resolution),
    }
    client.call("SetSceneItemTransform", {"sceneName": scene, "sceneItemId": item_id, "sceneItemTransform": transform})
    client.call("SetSceneItemEnabled", {"sceneName": scene, "sceneItemId": item_id, "sceneItemEnabled": True})
    client.call("SetSceneItemLocked", {"sceneName": scene, "sceneItemId": item_id, "sceneItemLocked": True})


@dataclass
class SetupReport:
    applied: dict
    warnings: list[str] = field(default_factory=list)


def apply_setup(
    client: ObsClient,
    desired: DesiredSetup,
    progress: Callable[[str], None] = lambda _m: None,
    profile_dir_finder: Callable[[str], Optional[Path]] = obs_launcher.find_profile_dir,
) -> SetupReport:
    warnings: list[str] = []
    if client.call("GetRecordStatus").get("outputActive"):
        raise NeedsAction("recording", "녹화 중에는 OBS 설정을 바꿀 수 없어요. 녹화를 먼저 멈춰 주세요.")

    progress("OBS 프로필 준비 중…")
    _ensure_profile(client, desired.profile)

    progress("녹화 형식 설정 중…")
    desired.record_dir.mkdir(parents=True, exist_ok=True)
    params = [
        ("Output", "Mode", "Advanced"),
        ("Output", "FilenameFormatting", desired.filename_format),
        ("AdvOut", "RecType", "Standard"),
        ("AdvOut", "RecFilePath", str(desired.record_dir)),
        ("AdvOut", "RecFormat2", "mkv"),
        ("AdvOut", "RecEncoder", desired.encoder),
        ("AdvOut", "RecTracks", "1"),
        ("AdvOut", "RecUseRescale", "false"),
        ("AdvOut", "RecSplitFile", "false"),
    ]
    for category, name, value in params:
        client.call("SetProfileParameter", {"parameterCategory": category, "parameterName": name, "parameterValue": value})

    profile_dir = profile_dir_finder(desired.profile)
    if profile_dir is not None:
        enc = encoder_settings(desired.encoder, desired.cqp, desired.preset)
        (profile_dir / "recordEncoder.json").write_text(json.dumps(enc), encoding="utf-8")
    else:
        warnings.append("OBS 프로필 폴더를 찾지 못해 화질(CQP) 설정을 적용하지 못했어요.")

    progress("OBS에 설정 반영 중…")
    _reload_profile(client, desired.profile)

    # after the reload: a profile switch re-reads [Video] from disk and would undo this
    progress("화면 크기와 프레임률 설정 중…")
    fw, fh = desired.layout.frame_size
    client.call(
        "SetVideoSettings",
        {
            "fpsNumerator": desired.fps.numerator,
            "fpsDenominator": desired.fps.denominator,
            "baseWidth": fw,
            "baseHeight": fh,
            "outputWidth": fw,
            "outputHeight": fh,
        },
    )


    progress("게임 화면 캡처 구성 중…")
    main_id, ammo_id = ensure_capture_input(
        client, desired.scene, desired.input_name, desired.capture_method, desired.capture_window
    )
    lay = desired.layout
    _place_item(client, desired.scene, main_id, lay.main_source, lay.main_frame, desired.resolution)
    if lay.ammo_source is not None and lay.ammo_frame is not None:
        _place_item(client, desired.scene, ammo_id, lay.ammo_source, lay.ammo_frame, desired.resolution)

    progress("설정 확인 중…")
    issues = check_setup(client, desired)
    if issues:
        warnings.extend(issues)

    applied = desired.signature()
    applied["display_refresh"] = (
        [desired.display_refresh.numerator, desired.display_refresh.denominator] if desired.display_refresh else None
    )
    applied["scene_items"] = {"main": main_id, "ammo": ammo_id}
    applied["applied_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    return SetupReport(applied=applied, warnings=warnings)


def check_setup(client: ObsClient, desired: DesiredSetup) -> list[str]:
    """Live comparison of OBS state with what we want. Empty list = all good."""
    issues: list[str] = []
    if client.call("GetProfileList").get("currentProfileName") != desired.profile:
        issues.append("OBS 프로필이 바뀌어 있어요")
        return issues
    cur = client.call("GetCurrentProgramScene")
    if (cur.get("sceneName") or cur.get("currentProgramSceneName")) != desired.scene:
        issues.append("OBS 장면이 바뀌어 있어요")
    v = client.call("GetVideoSettings")
    fw, fh = desired.layout.frame_size
    if (v.get("baseWidth"), v.get("baseHeight"), v.get("outputWidth"), v.get("outputHeight")) != (fw, fh, fw, fh):
        issues.append("OBS 화면 크기가 녹화 레이아웃과 달라요")
    if Fraction(int(v.get("fpsNumerator", 0)), max(1, int(v.get("fpsDenominator", 1)))) != desired.fps:
        issues.append("OBS 프레임률이 설정과 달라요")
    try:
        mode = client.call("GetProfileParameter", {"parameterCategory": "Output", "parameterName": "Mode"})
        if (mode.get("parameterValue") or "").lower() != "advanced":
            issues.append("OBS 출력 모드가 바뀌어 있어요")
        enc = client.call("GetProfileParameter", {"parameterCategory": "AdvOut", "parameterName": "RecEncoder"})
        if enc.get("parameterValue") != desired.encoder:
            issues.append("OBS 녹화 인코더가 바뀌어 있어요")
    except ObsRequestError:
        pass
    inputs = client.call("GetInputList").get("inputs", [])
    if not any(i.get("inputName") == desired.input_name for i in inputs):
        issues.append("게임 캡처 소스가 없어요")
    return issues


def capture_source_size(client: ObsClient, scene: str, input_name: str) -> Optional[tuple[int, int]]:
    """Actual size of the captured game image, or None if nothing is captured yet."""
    try:
        items = client.call("GetSceneItemList", {"sceneName": scene}).get("sceneItems", [])
    except ObsRequestError:
        return None
    for item in items:
        if item.get("sourceName") == input_name:
            t = client.call(
                "GetSceneItemTransform", {"sceneName": scene, "sceneItemId": item["sceneItemId"]}
            ).get("sceneItemTransform", {})
            w, h = int(t.get("sourceWidth", 0)), int(t.get("sourceHeight", 0))
            return (w, h) if w > 0 and h > 0 else None
    return None


def screenshot_source(client: ObsClient, input_name: str) -> bytes:
    """Full-resolution PNG of the capture input (uncropped game screen)."""
    try:
        r = client.call("GetSourceScreenshot", {"sourceName": input_name, "imageFormat": "png"}, timeout=20)
    except ObsRequestError as e:
        raise NeedsAction("no_game", "게임 화면을 가져오지 못했어요. 오버워치를 실행한 상태에서 다시 시도해 주세요.") from e
    data = r.get("imageData", "")
    if "," in data:
        data = data.split(",", 1)[1]
    png = base64.b64decode(data) if data else b""
    if len(png) < 100:
        raise NeedsAction("no_game", "게임 화면이 비어 있어요. 오버워치를 실행한 상태에서 다시 시도해 주세요.")
    return png


def layout_resolution_key(desired: DesiredSetup) -> str:
    return resolution_key(desired.resolution)
