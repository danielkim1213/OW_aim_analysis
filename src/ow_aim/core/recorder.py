"""Recording service (no GUI code).

All OBS work happens on one worker thread. The GUI calls the public methods (which return
Futures) and receives `on_state` / `on_notice` callbacks from the worker thread.

One-button flow (toggle): connect (launch OBS if needed) -> make sure OBS settings match the
current resolution/refresh -> StartRecord. RecordStateChanged events drive the rest, so
recordings started/stopped from OBS itself also get a .meta.json.
"""

from __future__ import annotations

import enum
import logging
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Optional

from ow_aim.core import display, obs_launcher, obs_setup
from ow_aim.core.config import Config
from ow_aim.core.meta import StatsSnapshot, build_meta, stats_delta, write_meta
from ow_aim.core.obs_client import ObsClient, ObsConnectionError, ObsError, ObsRequestError
from ow_aim.core.obs_setup import NeedsAction

log = logging.getLogger(__name__)

START_TIMEOUT_S = 8.0
RECONNECT_INTERVAL_S = 3.0
LAUNCH_TIMEOUT_S = 40.0


class Phase(str, enum.Enum):
    OFFLINE = "offline"
    CONNECTING = "connecting"
    READY = "ready"
    NEEDS_ACTION = "needs_action"
    BUSY = "busy"
    RECORDING = "recording"
    STOPPING = "stopping"


@dataclass(frozen=True)
class RecorderState:
    phase: Phase = Phase.OFFLINE
    message: str = ""
    action: Optional[str] = None
    resolution: Optional[tuple[int, int]] = None
    fps: Optional[float] = None
    game_visible: Optional[bool] = None
    obs_version: Optional[str] = None
    recording_started: Optional[float] = None  # time.monotonic() at start
    live: Optional[dict] = None


@dataclass
class _Session:
    started_at: str
    started_mono: float
    stats_start: StatsSnapshot
    video_settings: dict
    applied: Optional[dict]
    obs_version: dict
    partial: bool = False
    foreign: bool = False


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _port_open(host: str, port: int, timeout: float = 0.3) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class RecorderService:
    def __init__(
        self,
        cfg: Config,
        on_state: Callable[[RecorderState], None] = lambda s: None,
        on_notice: Callable[[str, dict], None] = lambda k, d: None,
        client_factory: Optional[Callable[..., ObsClient]] = None,
        launcher: Any = obs_launcher,
        monitors: Callable[[], list[display.Monitor]] = display.list_monitors,
        port_probe: Optional[Callable[[str, int], bool]] = None,
    ):
        self.cfg = cfg
        self.on_state = on_state
        self.on_notice = on_notice
        self.client_factory = client_factory or ObsClient
        self.launcher = launcher
        self.monitors = monitors
        self.port_probe = port_probe or _port_open
        self._q: "queue.Queue[tuple[Callable[[], Any], Optional[Future]]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._client: Optional[ObsClient] = None
        self._state = RecorderState()
        self._session: Optional[_Session] = None
        self._start_requested_at: Optional[float] = None
        self._last_reconnect = 0.0
        self._handled_outputs: set[str] = set()

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        self._q.put((lambda: None, None))
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._client is not None:
            self._client.close()

    @property
    def state(self) -> RecorderState:
        return self._state

    # ------------------------------------------------------------------ public API (thread-safe)
    def _submit(self, fn: Callable[[], Any]) -> Future:
        fut: Future = Future()
        self._q.put((fn, fut))
        return fut

    def connect(self, launch: bool = True) -> Future:
        """Connect to OBS (launching it if allowed) and evaluate readiness. Returns OBS version info."""

        def job():
            self._ensure_connected(launch)
            try:
                self._evaluate(apply_if_needed=False, quiet=True)
            except NeedsAction as e:
                # connected fine; something else (e.g. ammo region) still needs the user
                self._set_state(phase=Phase.NEEDS_ACTION, message=e.message, action=e.code)
            return dict(self._client.server_info) if self._client else {}

        return self._submit(job)

    def refresh(self) -> Future:
        """Re-check readiness without launching OBS (e.g. after settings changed)."""

        def job():
            if self._client is None or not self._client.connected:
                self._background_reconnect()
                return None
            return self._evaluate(apply_if_needed=False, quiet=True)

        return self._submit(job)

    def apply_setup(self) -> Future:
        def job():
            self._ensure_connected(True)
            return self._evaluate(apply_if_needed=True, force_apply=True)

        return self._submit(job)

    def toggle(self) -> Future:
        return self._submit(self._toggle)

    def start_recording(self) -> Future:
        return self._submit(self._start_recording)

    def stop_recording(self) -> Future:
        return self._submit(self._stop_recording)

    def screenshot(self) -> Future:
        """PNG bytes of the full game screen as OBS captures it, plus its (w, h)."""
        return self._submit(self._screenshot)

    # ------------------------------------------------------------------ worker loop
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                fn, fut = self._q.get(timeout=1.0)
            except queue.Empty:
                self._tick()
                continue
            if fut is not None and not fut.set_running_or_notify_cancel():
                continue
            try:
                result = fn()
            except NeedsAction as e:
                phase = Phase.OFFLINE if e.code == "obs_offline" else Phase.NEEDS_ACTION
                self._set_state(phase=phase, message=e.message, action=e.code)
                if fut is not None:
                    fut.set_exception(e)
            except ObsConnectionError as e:
                log.info("OBS connection problem: %s", e)
                self._drop_client()
                self._set_state(phase=Phase.OFFLINE, message="OBS와 연결되지 않았어요", action="connect")
                if fut is not None:
                    fut.set_exception(e)
            except Exception as e:  # noqa: BLE001 - surface every failure to the UI
                log.exception("recorder job failed")
                if self._state.phase in (Phase.BUSY, Phase.CONNECTING):
                    self._set_state(phase=Phase.NEEDS_ACTION, message=f"문제가 생겼어요: {e}", action="retry")
                if fut is not None:
                    fut.set_exception(e)
            else:
                if fut is not None:
                    fut.set_result(result)
            self._tick()

    def _tick(self) -> None:
        now = time.monotonic()
        if self._session is not None and self._client is not None and self._client.connected:
            try:
                stats = StatsSnapshot.from_obs(self._client.call("GetStats"))
                self._set_state(live=stats_delta(self._session.stats_start, stats))
            except ObsError:
                pass
        if self._start_requested_at is not None and now - self._start_requested_at > START_TIMEOUT_S:
            self._start_requested_at = None
            if self._session is None:
                self._set_state(
                    phase=Phase.NEEDS_ACTION,
                    action="start_failed",
                    message=(
                        "녹화가 시작되지 않았어요. OBS에 답을 기다리는 창이 떠 있는지 확인해 주세요. "
                        "계속 안 되면 설정에서 인코더를 H.264로 바꿔 보세요."
                    ),
                )
                self.on_notice("error", {"message": "녹화를 시작하지 못했어요"})
        if (self._client is None or not self._client.connected) and now - self._last_reconnect > RECONNECT_INTERVAL_S:
            self._last_reconnect = now
            if self._state.phase in (Phase.OFFLINE, Phase.NEEDS_ACTION) and self._state.action in (
                None,
                "connect",
                "obs_offline",
            ):
                self._background_reconnect()

    def _background_reconnect(self) -> None:
        port = self.launcher.read_websocket_config().port
        if not self.port_probe(self.cfg.get("obs.host", "localhost"), port):
            if self._state.action != "obs_offline":
                self._set_state(
                    phase=Phase.OFFLINE,
                    message="OBS가 꺼져 있어요. 녹화 버튼을 누르면 자동으로 켜져요.",
                    action="obs_offline",
                )
            return
        try:
            self._ensure_connected(launch=False, quiet=True)
            self._evaluate(apply_if_needed=False, quiet=True)
        except NeedsAction as e:
            self._set_state(phase=Phase.NEEDS_ACTION, message=e.message, action=e.code)
        except ObsError:
            pass
        except Exception:
            log.exception("background reconnect failed")

    # ------------------------------------------------------------------ state helpers
    def _set_state(self, **changes) -> None:
        self._state = replace(self._state, **changes)
        try:
            self.on_state(self._state)
        except Exception:
            log.exception("on_state callback failed")

    def _drop_client(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
        self._client = None

    # ------------------------------------------------------------------ connection
    def _ensure_connected(self, launch: bool, quiet: bool = False) -> None:
        if self._client is not None and self._client.connected:
            return
        self._drop_client()
        ws = self.launcher.read_websocket_config()
        running = self.launcher.is_obs_running()
        if not running:
            if not launch:
                raise NeedsAction("obs_offline", "OBS가 꺼져 있어요. 녹화 버튼을 누르면 자동으로 켜져요.")
            exe = self.launcher.find_obs_exe()
            if exe is None:
                raise NeedsAction("obs_missing", "OBS가 설치되어 있지 않아요. OBS Studio를 설치해 주세요.")
            port = int(self.cfg.get("obs.port", 4455))
            if not ws.usable or ws.port != port:
                ws = self.launcher.write_websocket_config(port)
            self._set_state(phase=Phase.CONNECTING, message="OBS 실행 중…", action=None)
            self.launcher.prepare_obs_first_run()
            self.launcher.launch_obs(exe)
            deadline = time.monotonic() + LAUNCH_TIMEOUT_S
            last_err: Optional[Exception] = None
            while time.monotonic() < deadline:
                try:
                    self._connect_client(ws)
                    return
                except ObsConnectionError as e:
                    last_err = e
                    time.sleep(0.7)
            raise ObsConnectionError(f"OBS가 켜졌지만 연결되지 않았어요: {last_err}")
        if not ws.usable:
            raise NeedsAction(
                "obs_restart",
                "OBS 원격 제어(웹소켓)가 꺼져 있어요. OBS를 종료하면 자동으로 설정한 뒤 다시 켜 드릴게요.",
            )
        if not quiet:
            self._set_state(phase=Phase.CONNECTING, message="OBS에 연결 중…", action=None)
        self._connect_client(ws)

    def _connect_client(self, ws) -> None:
        client = self.client_factory(
            host=self.cfg.get("obs.host", "localhost"),
            port=ws.port,
            password=ws.password,
            on_event=self._on_event,
            on_disconnect=self._on_disconnect,
        )
        client.connect(timeout=3.0)
        # Right after launch the websocket accepts connections while OBS is still loading
        # (requests fail with code 207 "not ready") — wait for it.
        deadline = time.monotonic() + LAUNCH_TIMEOUT_S
        while True:
            try:
                status = client.call("GetRecordStatus")
                break
            except ObsRequestError as e:
                if e.code != 207 or time.monotonic() > deadline:
                    client.close()
                    raise
                self._set_state(phase=Phase.CONNECTING, message="OBS 준비 중…", action=None)
                time.sleep(0.5)
        if not client.server_info:
            try:
                client.server_info = client.call("GetVersion")
            except ObsError:
                pass
        self._client = client
        info = client.server_info or {}
        self._set_state(obs_version=info.get("obsVersion"))
        if status.get("outputActive") and self._session is None:
            self._begin_session(partial=True)

    def _on_event(self, event_type: str, data: dict) -> None:
        # called on the websocket reader thread -> hand over to the worker
        if event_type == "RecordStateChanged":
            self._q.put((lambda: self._handle_record_state(data), None))
        elif event_type in ("CurrentProfileChanged", "CurrentProgramSceneChanged", "VideoSettingsChanged"):
            self._q.put((lambda: self._evaluate_if_idle(), None))
        elif event_type == "ExitStarted":
            self._q.put((self._handle_disconnect, None))

    def _on_disconnect(self) -> None:
        self._q.put((self._handle_disconnect, None))

    def _handle_disconnect(self) -> None:
        was_recording = self._session is not None
        self._drop_client()
        self._session = None
        self._start_requested_at = None
        self._set_state(
            phase=Phase.OFFLINE,
            message="OBS가 종료됐어요. 녹화 버튼을 누르면 다시 켜져요.",
            action="obs_offline",
            recording_started=None,
            live=None,
        )
        if was_recording:
            self.on_notice("error", {"message": "녹화 중에 OBS가 종료됐어요. 영상 파일은 OBS 녹화 폴더에 남아 있을 수 있어요."})

    # ------------------------------------------------------------------ readiness / setup
    def _selected_monitor(self) -> Optional[display.Monitor]:
        mons = self.monitors()
        return display.find_monitor(mons, self.cfg.get("app.monitor")) or display.pick_default_monitor(mons)

    def _evaluate_if_idle(self) -> None:
        if self._session is None and self._state.phase in (Phase.READY, Phase.NEEDS_ACTION):
            try:
                self._evaluate(apply_if_needed=False, quiet=True)
            except (NeedsAction, ObsError):
                pass

    def _evaluate(self, apply_if_needed: bool, force_apply: bool = False, quiet: bool = False):
        if self._client is None or not self._client.connected:
            raise ObsConnectionError("OBS와 연결되어 있지 않습니다")
        if self._session is not None:
            return None
        mon = self._selected_monitor()
        if mon is None:
            raise NeedsAction("monitor", "모니터를 찾지 못했어요.")
        resolution = mon.resolution
        refresh = mon.refresh

        scene = self.cfg.get("obs.scene")
        input_name = self.cfg.get("obs.input_name")
        game_size = obs_setup.capture_source_size(self._client, scene, input_name)
        if game_size is not None and game_size != resolution:
            # game runs at a different resolution than the desktop -> follow the game
            resolution = game_size
        try:
            desired = obs_setup.build_desired(self.cfg, resolution, refresh)
        except NeedsAction as e:
            if e.code == "ammo" and game_size is not None and game_size != mon.resolution:
                e.message = (
                    f"게임이 {resolution[0]}×{resolution[1]}로 실행 중인데, 이 해상도의 탄창 영역이 아직 없어요."
                )
            raise

        applied = self.cfg.applied or {}
        comparable = {k: v for k, v in applied.items() if k not in ("display_refresh", "applied_at", "scene_items")}
        needs = force_apply or comparable != desired.signature()
        issues: list[str] = []
        if not needs:
            issues = obs_setup.check_setup(self._client, desired)
            needs = bool(issues)

        report = None
        if needs:
            if not apply_if_needed:
                reason = issues[0] if issues else "OBS 설정을 현재 화면에 맞춰야 해요"
                self._set_state(
                    phase=Phase.READY,
                    message=f"{reason} — 녹화 버튼을 누르면 자동으로 맞춰요",
                    action=None,
                    resolution=desired.resolution,
                    fps=float(desired.fps),
                    game_visible=game_size is not None,
                )
                return None
            self._set_state(phase=Phase.BUSY, message="OBS 설정 적용 중…", action=None)
            report = obs_setup.apply_setup(
                self._client,
                desired,
                progress=lambda m: self._set_state(phase=Phase.BUSY, message=m),
                profile_dir_finder=self.launcher.find_profile_dir,
            )
            self.cfg.set("applied", report.applied)
            for w in report.warnings:
                self.on_notice("warning", {"message": w})

        self._set_state(
            phase=Phase.READY,
            message="준비됨",
            action=None,
            resolution=desired.resolution,
            fps=float(desired.fps),
            game_visible=game_size is not None,
        )
        return report

    # ------------------------------------------------------------------ recording
    def _toggle(self):
        if self._session is not None or self._state.phase == Phase.RECORDING:
            return self._stop_recording()
        return self._start_recording()

    def _start_recording(self):
        if self._session is not None:
            return None
        self._ensure_connected(launch=True)
        self._evaluate(apply_if_needed=True)
        status = self._client.call("GetRecordStatus")
        if status.get("outputActive"):
            if self._session is None:
                self._begin_session(partial=True)
            return None
        self._set_state(phase=Phase.BUSY, message="녹화 시작 중…", action=None)
        self._start_requested_at = time.monotonic()
        self._client.call("StartRecord")
        return None

    def _stop_recording(self):
        if self._client is None or not self._client.connected:
            return None
        status = self._client.call("GetRecordStatus")
        if not status.get("outputActive"):
            return None
        self._set_state(phase=Phase.STOPPING, message="녹화 저장 중…")
        self._client.call("StopRecord")
        return None

    def _begin_session(self, partial: bool) -> None:
        c = self._client
        assert c is not None
        stats = StatsSnapshot.from_obs(c.call("GetStats"))
        video = c.call("GetVideoSettings")
        foreign = False
        try:
            prof = c.call("GetProfileList").get("currentProfileName")
            cur = c.call("GetCurrentProgramScene")
            scene_name = cur.get("sceneName") or cur.get("currentProgramSceneName")
            foreign = prof != self.cfg.get("obs.profile") or scene_name != self.cfg.get("obs.scene")
        except ObsError:
            pass
        self._session = _Session(
            started_at=_now_iso(),
            started_mono=time.monotonic(),
            stats_start=stats,
            video_settings=video,
            applied=self.cfg.applied,
            obs_version=dict(c.server_info or {}),
            partial=partial,
            foreign=foreign,
        )
        self._start_requested_at = None
        self._set_state(
            phase=Phase.RECORDING,
            message="녹화 중",
            action=None,
            recording_started=self._session.started_mono,
            live=stats_delta(stats, stats),
        )
        self.on_notice("record_started", {"partial": partial, "foreign": foreign})

    def _handle_record_state(self, data: dict) -> None:
        state = data.get("outputState", "")
        if state == "OBS_WEBSOCKET_OUTPUT_STARTED":
            if self._session is None and self._client is not None and self._client.connected:
                self._begin_session(partial=False)
        elif state == "OBS_WEBSOCKET_OUTPUT_STOPPING":
            self._set_state(phase=Phase.STOPPING, message="녹화 저장 중…")
        elif state == "OBS_WEBSOCKET_OUTPUT_STOPPED":
            self._finish_session(data.get("outputPath"))

    def _finish_session(self, output_path: Optional[str]) -> None:
        session = self._session
        self._session = None
        self._start_requested_at = None
        ended = _now_iso()
        payload: dict = {"video": output_path}
        if session is None:
            if not output_path:
                self.on_notice("error", {"message": "녹화를 시작하지 못했어요. OBS 로그를 확인해 주세요."})
        elif not output_path:
            self.on_notice("error", {"message": "녹화 파일 경로를 받지 못해 메타데이터를 저장하지 못했어요."})
        elif output_path in self._handled_outputs:
            pass
        else:
            self._handled_outputs.add(output_path)
            stats: dict = {}
            if self._client is not None and self._client.connected:
                try:
                    end = StatsSnapshot.from_obs(self._client.call("GetStats"))
                    stats = stats_delta(session.stats_start, end)
                except ObsError:
                    stats = {}
            payload["stats"] = stats
            payload["duration_s"] = time.monotonic() - session.started_mono
            if session.foreign or not session.applied:
                payload["warning"] = "OW 분석용 OBS 설정이 아닌 상태에서 녹화돼 메타데이터를 만들지 않았어요."
            else:
                meta = build_meta(
                    video_file=output_path,
                    started_at=session.started_at,
                    ended_at=ended,
                    duration_s=payload["duration_s"],
                    applied=session.applied,
                    video_settings=session.video_settings,
                    obs_version=session.obs_version,
                    stats=stats,
                    stats_partial=session.partial,
                )
                try:
                    payload["meta"] = str(write_meta(output_path, meta))
                except OSError as e:
                    payload["warning"] = f"메타데이터 저장 실패: {e}"
                drop = stats.get("drop_ratio", 0.0)
                if drop > float(self.cfg.get("record.drop_warning_ratio", 0.05)):
                    payload["warning"] = (
                        f"놓친 프레임이 {drop * 100:.1f}%예요. 반응속도 같은 시간 지표는 정확도가 떨어질 수 있어요."
                    )
            self.on_notice("record_stopped", payload)
        self._set_state(phase=Phase.READY, message="준비됨", recording_started=None, live=None)
        try:
            self._evaluate(apply_if_needed=False, quiet=True)
        except (NeedsAction, ObsError):
            pass

    # ------------------------------------------------------------------ screenshot for ammo picking
    def _screenshot(self):
        self._ensure_connected(launch=True)
        scene = self.cfg.get("obs.scene")
        name = self.cfg.get("obs.input_name")
        obs_setup.ensure_capture_input(
            self._client, scene, name, self.cfg.get("obs.capture.method"), self.cfg.get("obs.capture.window")
        )
        size = None
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            size = obs_setup.capture_source_size(self._client, scene, name)
            if size:
                break
            time.sleep(0.5)
        if not size:
            raise NeedsAction("no_game", "오버워치 화면이 잡히지 않았어요. 게임을 켠 상태(연습장 등)에서 다시 시도해 주세요.")
        png = obs_setup.screenshot_source(self._client, name)
        return png, size
