"""Settings: config/default.yaml (shipped) overlaid by config/local.yaml (per user, auto-written)."""

from __future__ import annotations

import copy
import os
import threading
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml

from ow_aim.core import winutil
from ow_aim.core.layout import Rect, resolution_key

_MISSING = object()


def project_root() -> Path:
    env = os.environ.get("OW_AIM_HOME")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3]


def deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        out = dict(base)
        for k, v in override.items():
            out[k] = deep_merge(base.get(k), v) if k in base else copy.deepcopy(v)
        return out
    return copy.deepcopy(override)


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


class Config:
    def __init__(self, default_path: Optional[Path] = None, local_path: Optional[Path] = None):
        root = project_root()
        self.default_path = Path(default_path) if default_path else root / "config" / "default.yaml"
        self.local_path = Path(local_path) if local_path else root / "config" / "local.yaml"
        self._lock = threading.RLock()
        self.reload()

    def reload(self) -> None:
        with self._lock:
            self._default = _load_yaml(self.default_path)
            self._local = _load_yaml(self.local_path)
            self._merged = deep_merge(self._default, self._local)

    # ---- generic access -------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        with self._lock:
            node: Any = self._merged
            for part in dotted.split("."):
                if not isinstance(node, dict) or part not in node:
                    return default
                node = node[part]
            return copy.deepcopy(node)

    def set(self, dotted: str, value: Any, save: bool = True) -> None:
        with self._lock:
            parts = dotted.split(".")
            node = self._local
            for part in parts[:-1]:
                nxt = node.get(part)
                if not isinstance(nxt, dict):
                    nxt = {}
                    node[part] = nxt
                node = nxt
            node[parts[-1]] = copy.deepcopy(value)
            self._merged = deep_merge(self._default, self._local)
            if save:
                self.save()

    def delete(self, dotted: str, save: bool = True) -> None:
        with self._lock:
            parts = dotted.split(".")
            node = self._local
            for part in parts[:-1]:
                node = node.get(part)
                if not isinstance(node, dict):
                    return
            node.pop(parts[-1], None)
            self._merged = deep_merge(self._default, self._local)
            if save:
                self.save()

    def save(self) -> None:
        with self._lock:
            self.local_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.local_path.with_suffix(".yaml.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write("# 앱이 자동으로 관리하는 사용자 설정입니다.\n")
                yaml.safe_dump(self._local, f, allow_unicode=True, sort_keys=False)
            os.replace(tmp, self.local_path)

    # ---- typed helpers ----------------------------------------------------
    def ammo_for(self, resolution: Sequence[int]) -> Optional[Rect]:
        table = self.get("layout.ammo_by_resolution") or {}
        rect = table.get(resolution_key(resolution))
        return Rect.from_seq(rect) if rect else None

    def set_ammo(self, resolution: Sequence[int], rect: Rect) -> None:
        self.set(f"layout.ammo_by_resolution.{resolution_key(resolution)}", rect.to_list())

    def ammo_resolutions(self) -> list[str]:
        return sorted((self.get("layout.ammo_by_resolution") or {}).keys())

    def record_directory(self) -> Path:
        d = self.get("record.directory")
        return Path(d) if d else winutil.videos_folder() / "OW_aim"

    @property
    def applied(self) -> Optional[dict]:
        return self.get("applied")

    @property
    def is_first_run(self) -> bool:
        return not self.get("app.wizard_done", False)
