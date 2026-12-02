"""Training frames for the enemy detector, stored next to the app data.

Layout (all under <LOCALAPPDATA>/OW_aim_analysis/enemy_data/):
  images/<id>.jpg   the main region of one recorded frame (native resolution)
  items/<id>.json   boxes, hints and review state of that frame
  labels/<id>.txt   written when training starts (detector format), not the source of truth

Boxes are [x, y, w, h] in image pixels; classes are "body" and "head". The main region covers
the same view angles at every resolution, so enemies have the same relative size everywhere.
"""

from __future__ import annotations

import json
import os
import zlib
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

CLASSES = ("body", "head")
TODO, DONE, SKIP = "todo", "done", "skip"


def data_root() -> Path:
    env = os.environ.get("OW_AIM_ENEMY_DATA")
    if env:
        return Path(env)
    from ow_aim.core.winutil import app_data_dir

    return app_data_dir() / "enemy_data"


@dataclass
class Box:
    cls: str  # "body" | "head"
    box: list[float]  # x, y, w, h (image px)
    src: str = "draft"  # draft (outline method) | model | user
    conf: Optional[float] = None


@dataclass
class Item:
    id: str
    video: str
    t: float
    width: int
    height: int
    kind: str  # hit (a shot hit around here) | fire (shooting) | idle (not shooting)
    status: str = TODO
    boxes: list[Box] = field(default_factory=list)
    draft: list[Box] = field(default_factory=list)  # first proposal, for "start over"
    anchors: list[dict] = field(default_factory=list)  # {"kind": body|head, "x", "y"}: a shot hit here
    priority: float = 0.0
    reviewed_at: Optional[str] = None
    focal: Optional[float] = None

    @property
    def is_val(self) -> bool:
        """Stable held-out share (~15 %) for measuring the model: decided by the id, never changes."""
        return zlib.crc32(self.id.encode()) % 100 < 15

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "Item":
        d = dict(d)
        d["boxes"] = [Box(**b) for b in d.get("boxes", [])]
        d["draft"] = [Box(**b) for b in d.get("draft", [])]
        return cls(**d)


class Dataset:
    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root else data_root()
        self.images = self.root / "images"
        self.items_dir = self.root / "items"
        self.labels = self.root / "labels"
        for d in (self.images, self.items_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ---- items -------------------------------------------------------------
    def image_path(self, item_id: str) -> Path:
        return self.images / f"{item_id}.jpg"

    def _item_path(self, item_id: str) -> Path:
        return self.items_dir / f"{item_id}.json"

    def has(self, item_id: str) -> bool:
        return self._item_path(item_id).exists()

    def load(self, item_id: str) -> Item:
        return Item.from_json(json.loads(self._item_path(item_id).read_text(encoding="utf-8")))

    def save(self, item: Item) -> None:
        tmp = self._item_path(item.id).with_suffix(".tmp")
        tmp.write_text(json.dumps(item.to_json(), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self._item_path(item.id))

    def items(self) -> list[Item]:
        out = []
        for p in sorted(self.items_dir.glob("*.json")):
            try:
                out.append(Item.from_json(json.loads(p.read_text(encoding="utf-8"))))
            except (OSError, ValueError, TypeError):
                continue
        return out

    def add(self, item: Item, bgr) -> None:
        import cv2

        cv2.imwrite(str(self.image_path(item.id)), bgr, [cv2.IMWRITE_JPEG_QUALITY, 93])
        self.save(item)

    def mark(self, item: Item, status: str) -> None:
        item.status = status
        item.reviewed_at = datetime.now().isoformat(timespec="seconds") if status != TODO else None
        self.save(item)

    def delete_video(self, video: str) -> int:
        n = 0
        for it in self.items():
            if it.video == video:
                for p in (self.image_path(it.id), self._item_path(it.id), self.labels / f"{it.id}.txt"):
                    p.unlink(missing_ok=True)
                n += 1
        return n

    # ---- summaries ---------------------------------------------------------
    def stats(self, items: Optional[Iterable[Item]] = None) -> dict:
        items = list(items) if items is not None else self.items()
        done = [i for i in items if i.status == DONE]
        return {
            "total": len(items),
            "done": len(done),
            "skip": sum(1 for i in items if i.status == SKIP),
            "todo": sum(1 for i in items if i.status == TODO),
            "videos": len({i.video for i in items}),
            "bodies": sum(1 for i in done for b in i.boxes if b.cls == "body"),
            "heads": sum(1 for i in done for b in i.boxes if b.cls == "head"),
            "empty": sum(1 for i in done if not i.boxes),
        }

    def review_queue(self, items: Optional[list[Item]] = None) -> list[Item]:
        """Unreviewed frames, most useful first."""
        items = items if items is not None else self.items()
        todo = [i for i in items if i.status == TODO]
        return sorted(todo, key=lambda i: (-i.priority, i.video, i.t))


def item_id(video: Path | str, t: float) -> str:
    return f"{Path(video).stem}_{int(round(t * 1000)):08d}"
