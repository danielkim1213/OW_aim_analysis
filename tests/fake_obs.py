"""In-memory stand-in for OBS + obs-websocket, enough for setup/recorder tests."""

from __future__ import annotations

import base64
import itertools
import threading
from pathlib import Path
from typing import Callable, Optional

from ow_aim.core.obs_client import ObsConnectionError, ObsRequestError
from ow_aim.core.obs_launcher import WebsocketConfig


class FakeObs:
    """Shared OBS state; `client()` returns a factory compatible with ObsClient(...)."""

    def __init__(self):
        self.profiles = ["Untitled"]
        self.current_profile = "Untitled"
        self.profile_params: dict[tuple[str, str, str], str] = {}
        self.scenes = ["Scene"]
        self.current_scene = "Scene"
        self.inputs: dict[str, str] = {}  # name -> kind
        self.input_settings: dict[str, dict] = {}
        self.items: dict[str, list[dict]] = {"Scene": []}
        self.video = {"fpsNumerator": 60, "fpsDenominator": 1, "baseWidth": 1920, "baseHeight": 1080,
                      "outputWidth": 1920, "outputHeight": 1080}
        self.recording = False
        self.stats = {"renderSkippedFrames": 0, "renderTotalFrames": 0, "outputSkippedFrames": 0, "outputTotalFrames": 0}
        self.game_size: Optional[tuple[int, int]] = (1920, 1080)
        self.output_path = "C:/Videos/OW_aim/OW_test.mkv"
        self.calls: list[str] = []
        self.fail_start = False
        self._ids = itertools.count(1)
        self.clients: list["FakeClient"] = []

    def factory(self, **kwargs) -> "FakeClient":
        c = FakeClient(self, **kwargs)
        self.clients.append(c)
        return c

    def emit(self, event_type: str, data: dict) -> None:
        for c in self.clients:
            if c.connected and c.on_event:
                c.on_event(event_type, data)

    def advance_frames(self, total: int, render_skipped: int = 0, output_skipped: int = 0) -> None:
        self.stats["renderTotalFrames"] += total
        self.stats["outputTotalFrames"] += total
        self.stats["renderSkippedFrames"] += render_skipped
        self.stats["outputSkippedFrames"] += output_skipped

    # ---- request handling ----
    def handle(self, rt: str, d: dict) -> dict:
        self.calls.append(rt)
        if rt == "GetVersion":
            return {"obsVersion": "33.0.3", "obsWebSocketVersion": "5.6.0"}
        if rt == "GetStats":
            return dict(self.stats)
        if rt == "GetRecordStatus":
            return {"outputActive": self.recording}
        if rt == "GetProfileList":
            return {"profiles": list(self.profiles), "currentProfileName": self.current_profile}
        if rt == "CreateProfile":
            self.profiles.append(d["profileName"])
            self.current_profile = d["profileName"]
            return {}
        if rt == "SetCurrentProfile":
            if d["profileName"] not in self.profiles:
                raise ObsRequestError(rt, 600, "no such profile")
            self.current_profile = d["profileName"]
            return {}
        if rt == "RemoveProfile":
            self.profiles.remove(d["profileName"])
            return {}
        if rt == "SetVideoSettings":
            if self.recording:
                raise ObsRequestError(rt, 500, "outputs active")
            for k, v in d.items():
                self.video[k] = v
            return {}
        if rt == "GetVideoSettings":
            return dict(self.video)
        if rt == "SetProfileParameter":
            self.profile_params[(self.current_profile, d["parameterCategory"], d["parameterName"])] = d["parameterValue"]
            return {}
        if rt == "GetProfileParameter":
            v = self.profile_params.get((self.current_profile, d["parameterCategory"], d["parameterName"]))
            return {"parameterValue": v, "defaultParameterValue": None}
        if rt == "GetSceneList":
            return {"scenes": [{"sceneName": s} for s in self.scenes]}
        if rt == "CreateScene":
            self.scenes.append(d["sceneName"])
            self.items[d["sceneName"]] = []
            return {}
        if rt == "SetCurrentProgramScene":
            self.current_scene = d["sceneName"]
            return {}
        if rt == "GetCurrentProgramScene":
            return {"sceneName": self.current_scene, "currentProgramSceneName": self.current_scene}
        if rt == "GetInputList":
            return {"inputs": [{"inputName": n, "inputKind": k, "unversionedInputKind": k} for n, k in self.inputs.items()]}
        if rt == "CreateInput":
            self.inputs[d["inputName"]] = d["inputKind"]
            self.input_settings[d["inputName"]] = dict(d["inputSettings"])
            return {"sceneItemId": self._add_item(d["sceneName"], d["inputName"])}
        if rt == "RemoveInput":
            self.inputs.pop(d["inputName"])
            for items in self.items.values():
                items[:] = [i for i in items if i["sourceName"] != d["inputName"]]
            return {}
        if rt == "SetInputSettings":
            self.input_settings[d["inputName"]].update(d["inputSettings"])
            return {}
        if rt == "GetSceneItemList":
            if d["sceneName"] not in self.items:
                raise ObsRequestError(rt, 600, "No source was found by the name")
            return {"sceneItems": [dict(i) for i in self.items[d["sceneName"]]]}
        if rt == "CreateSceneItem":
            return {"sceneItemId": self._add_item(d["sceneName"], d["sourceName"])}
        if rt == "RemoveSceneItem":
            self.items[d["sceneName"]][:] = [i for i in self.items[d["sceneName"]] if i["sceneItemId"] != d["sceneItemId"]]
            return {}
        if rt == "SetSceneItemTransform":
            self._item(d["sceneName"], d["sceneItemId"])["transform"].update(d["sceneItemTransform"])
            return {}
        if rt == "GetSceneItemTransform":
            t = dict(self._item(d["sceneName"], d["sceneItemId"])["transform"])
            w, h = self.game_size or (0, 0)
            t.update({"sourceWidth": w, "sourceHeight": h})
            return {"sceneItemTransform": t}
        if rt in ("SetSceneItemEnabled", "SetSceneItemLocked"):
            return {}
        if rt == "StartRecord":
            if self.recording:
                raise ObsRequestError(rt, 500, "already active")
            if not self.fail_start:
                threading.Thread(target=self._start_later, daemon=True).start()
            return {}
        if rt == "StopRecord":
            if not self.recording:
                raise ObsRequestError(rt, 501, "not active")
            threading.Thread(target=self._stop_later, daemon=True).start()
            return {"outputPath": self.output_path}
        if rt == "GetSourceScreenshot":
            return {"imageData": "data:image/png;base64," + base64.b64encode(b"\x89PNG" + b"0" * 200).decode()}
        raise ObsRequestError(rt, 204, "unknown request in fake")

    def _add_item(self, scene: str, source: str) -> int:
        item_id = next(self._ids)
        self.items[scene].append({"sceneItemId": item_id, "sourceName": source, "transform": {}})
        return item_id

    def _item(self, scene: str, item_id: int) -> dict:
        for i in self.items[scene]:
            if i["sceneItemId"] == item_id:
                return i
        raise ObsRequestError("item", 600, "no such item")

    def _start_later(self):
        self.recording = True
        self.emit("RecordStateChanged", {"outputActive": True, "outputState": "OBS_WEBSOCKET_OUTPUT_STARTED"})

    def _stop_later(self):
        self.emit("RecordStateChanged", {"outputActive": False, "outputState": "OBS_WEBSOCKET_OUTPUT_STOPPING"})
        self.recording = False
        self.emit(
            "RecordStateChanged",
            {"outputActive": False, "outputState": "OBS_WEBSOCKET_OUTPUT_STOPPED", "outputPath": self.output_path},
        )


class FakeClient:
    def __init__(self, obs: FakeObs, host="localhost", port=4455, password="", on_event=None, on_disconnect=None, **_):
        self.obs = obs
        self.on_event: Optional[Callable] = on_event
        self.on_disconnect = on_disconnect
        self.connected = False
        self.server_info: dict = {}

    def connect(self, timeout: float = 3.0) -> None:
        self.connected = True
        self.server_info = self.obs.handle("GetVersion", {})

    def call(self, request_type: str, data: Optional[dict] = None, timeout: float = 15.0) -> dict:
        if not self.connected:
            raise ObsConnectionError("not connected")
        return self.obs.handle(request_type, data or {})

    def close(self) -> None:
        self.connected = False


class FakeLauncher:
    def __init__(self, profile_root: Path, running: bool = True):
        self.running = running
        self.launched = 0
        self.profile_root = profile_root

    def read_websocket_config(self):
        return WebsocketConfig(True, 4455, True, "pw", True)

    def write_websocket_config(self, port=4455):
        return self.read_websocket_config()

    def is_obs_running(self):
        return self.running

    def find_obs_exe(self):
        return Path("C:/fake/obs64.exe")

    def prepare_obs_first_run(self):
        pass

    def launch_obs(self, exe, minimized=True):
        self.launched += 1
        self.running = True

    def find_profile_dir(self, name: str) -> Path:
        d = self.profile_root / name
        d.mkdir(parents=True, exist_ok=True)
        return d
