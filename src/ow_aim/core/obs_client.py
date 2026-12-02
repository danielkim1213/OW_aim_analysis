"""Minimal obs-websocket v5 client.

One websocket connection carries both requests and events. A reader thread routes responses to
waiting callers (so requests are safe from any thread) and events to `on_event`.
Only talks to the local OBS process; nothing here touches the game.
"""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
import logging
import threading
from typing import Any, Callable, Optional

import websocket

log = logging.getLogger(__name__)

# EventSubscription bit flags (obs-websocket protocol)
SUB_GENERAL = 1 << 0
SUB_CONFIG = 1 << 1
SUB_SCENES = 1 << 2
SUB_INPUTS = 1 << 3
SUB_OUTPUTS = 1 << 6
SUB_SCENE_ITEMS = 1 << 7
DEFAULT_SUBS = SUB_GENERAL | SUB_CONFIG | SUB_SCENES | SUB_INPUTS | SUB_OUTPUTS | SUB_SCENE_ITEMS


class ObsError(Exception):
    pass


class ObsConnectionError(ObsError):
    pass


class ObsAuthError(ObsConnectionError):
    pass


class ObsRequestError(ObsError):
    def __init__(self, request_type: str, code: int, comment: Optional[str]):
        self.request_type = request_type
        self.code = code
        self.comment = comment or ""
        super().__init__(f"{request_type} failed ({code}): {self.comment}")


def auth_response(password: str, salt: str, challenge: str) -> str:
    secret = base64.b64encode(hashlib.sha256((password + salt).encode()).digest())
    return base64.b64encode(hashlib.sha256(secret + challenge.encode()).digest()).decode()


class _Pending:
    __slots__ = ("event", "response")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.response: Optional[dict] = None


class ObsClient:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 4455,
        password: str = "",
        on_event: Optional[Callable[[str, dict], None]] = None,
        on_disconnect: Optional[Callable[[], None]] = None,
        subscriptions: int = DEFAULT_SUBS,
    ):
        self.host = host
        self.port = port
        self._password = password
        self.on_event = on_event
        self.on_disconnect = on_disconnect
        self.subscriptions = subscriptions
        self._ws: Optional[websocket.WebSocket] = None
        self._send_lock = threading.Lock()
        self._pending: dict[str, _Pending] = {}
        self._pending_lock = threading.Lock()
        self._ids = itertools.count(1)
        self._reader: Optional[threading.Thread] = None
        self._connected = threading.Event()
        self._closing = False
        self.rpc_version: Optional[int] = None
        self.server_info: dict = {}

    # ------------------------------------------------------------------
    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    def connect(self, timeout: float = 3.0) -> None:
        self._closing = False
        ws = websocket.WebSocket()
        try:
            ws.connect(f"ws://{self.host}:{self.port}", timeout=timeout)
            hello = json.loads(ws.recv())
            if hello.get("op") != 0:
                raise ObsConnectionError("unexpected hello from OBS")
            d = hello["d"]
            identify: dict[str, Any] = {"rpcVersion": 1, "eventSubscriptions": self.subscriptions}
            if "authentication" in d:
                if not self._password:
                    raise ObsAuthError("OBS 웹소켓 비밀번호가 필요합니다")
                a = d["authentication"]
                identify["authentication"] = auth_response(self._password, a["salt"], a["challenge"])
            ws.send(json.dumps({"op": 1, "d": identify}))
            try:
                resp = json.loads(ws.recv())
            except websocket.WebSocketConnectionClosedException as e:
                # OBS closes the socket with code 4009 on bad auth
                raise ObsAuthError("OBS 웹소켓 비밀번호가 맞지 않습니다") from e
            if resp.get("op") != 2:
                raise ObsConnectionError("OBS identify failed")
            self.rpc_version = resp["d"].get("negotiatedRpcVersion")
        except ObsError:
            ws.close()
            raise
        except (OSError, websocket.WebSocketException, ValueError) as e:
            ws.close()
            raise ObsConnectionError(f"OBS에 연결할 수 없습니다 ({self.host}:{self.port}): {e}") from e

        ws.settimeout(None)
        self._ws = ws
        self._connected.set()
        self._reader = threading.Thread(target=self._read_loop, name="obs-ws-reader", daemon=True)
        self._reader.start()
        try:
            self.server_info = self.call("GetVersion")
        except ObsError:
            self.server_info = {}

    def close(self) -> None:
        self._closing = True
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        if self._reader and self._reader is not threading.current_thread():
            self._reader.join(timeout=2)
        self._mark_disconnected(notify=False)

    # ------------------------------------------------------------------
    def call(self, request_type: str, data: Optional[dict] = None, timeout: float = 15.0) -> dict:
        if not self.connected or self._ws is None:
            raise ObsConnectionError("OBS와 연결되어 있지 않습니다")
        req_id = f"r{next(self._ids)}"
        pending = _Pending()
        with self._pending_lock:
            self._pending[req_id] = pending
        payload: dict[str, Any] = {"requestType": request_type, "requestId": req_id}
        if data:
            payload["requestData"] = data
        try:
            with self._send_lock:
                self._ws.send(json.dumps({"op": 6, "d": payload}))
        except (OSError, websocket.WebSocketException) as e:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            self._mark_disconnected()
            raise ObsConnectionError(f"OBS 연결이 끊어졌습니다: {e}") from e

        if not pending.event.wait(timeout):
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise ObsError(f"{request_type}: OBS 응답 시간 초과")
        resp = pending.response
        if resp is None:
            raise ObsConnectionError("OBS 연결이 끊어졌습니다")
        status = resp.get("requestStatus", {})
        if not status.get("result"):
            raise ObsRequestError(request_type, int(status.get("code", 0)), status.get("comment"))
        return resp.get("responseData") or {}

    # ------------------------------------------------------------------
    def _read_loop(self) -> None:
        ws = self._ws
        while ws is not None and self.connected:
            try:
                raw = ws.recv()
            except Exception:
                break
            if not raw:
                if not ws.connected:
                    break
                continue
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            op = msg.get("op")
            d = msg.get("d") or {}
            if op == 7:
                with self._pending_lock:
                    pending = self._pending.pop(d.get("requestId"), None)
                if pending is not None:
                    pending.response = d
                    pending.event.set()
            elif op == 5 and self.on_event is not None:
                try:
                    self.on_event(d.get("eventType", ""), d.get("eventData") or {})
                except Exception:
                    log.exception("event handler failed")
        self._mark_disconnected(notify=not self._closing)

    def _mark_disconnected(self, notify: bool = True) -> None:
        was = self.connected
        self._connected.clear()
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for p in pending:
            p.response = None
            p.event.set()
        if was and notify and self.on_disconnect is not None:
            try:
                self.on_disconnect()
            except Exception:
                log.exception("disconnect handler failed")
