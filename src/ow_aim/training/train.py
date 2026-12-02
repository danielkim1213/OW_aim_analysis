"""Train the enemy detector on the reviewed frames. Runs in its own process (the app starts it).

    python -m ow_aim.training.train [--epochs N] [--imgsz 960]

Progress is printed as lines starting with "@@" followed by JSON, which the app reads.
Steps: write labels -> train (graphics card) -> export for the analysis (ONNX) -> score it on the
held-out frames against the outline method -> re-propose boxes for frames not reviewed yet.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

BASE_MODEL = "yolo26n.pt"  # smallest current detector, pretrained on everyday photos
ASPECT = 1000 / 640


def emit(**kw) -> None:
    print("@@" + json.dumps(kw, ensure_ascii=False), flush=True)


def write_labels(ds) -> tuple[list[str], list[str]]:
    """Detector-format label files for every reviewed frame; returns (train images, val images)."""
    from ow_aim.training.dataset import CLASSES, DONE

    ds.labels.mkdir(parents=True, exist_ok=True)
    for p in ds.labels.glob("*.txt"):
        p.unlink()
    train, val = [], []
    for it in ds.items():
        if it.status != DONE or not ds.image_path(it.id).exists():
            continue
        lines = []
        for b in it.boxes:
            x, y, w, h = b.box
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(it.width), x + w), min(float(it.height), y + h)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            lines.append(f"{CLASSES.index(b.cls)} {(x1 + x2) / 2 / it.width:.6f} {(y1 + y2) / 2 / it.height:.6f} "
                         f"{(x2 - x1) / it.width:.6f} {(y2 - y1) / it.height:.6f}")
        (ds.labels / f"{it.id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        (val if it.is_val else train).append(str(ds.image_path(it.id)))
    return train, val


def auto_epochs(n: int) -> int:
    return int(min(150, max(60, 30000 // max(1, n))))


def warm_epochs(n: int) -> int:
    """Continuing from the last trained model: it already knows Overwatch, it only has to take in
    the newly checked frames (~12k images seen instead of ~30k: 194 frames -> 60 rounds, not 150)."""
    return int(min(60, max(30, 12000 // max(1, n))))


def previous_weights(out_dir: Path) -> Optional[Path]:
    """The last trained model (enemy_<time>.pt), to continue from."""
    found = sorted(out_dir.glob("enemy_2*.pt"))
    return found[-1] if found else None


def reprioritise(ds, model) -> int:
    """Frames not reviewed yet: show the new model's boxes as the proposal, unsure ones first."""
    import cv2

    from ow_aim.training.dataset import TODO, Box
    from ow_aim.training.sample import _covers, _jitter

    n = 0
    for it in ds.items():
        if it.status != TODO:
            continue
        untouched = [b.__dict__ for b in it.boxes] == [b.__dict__ for b in it.draft]
        img = cv2.imread(str(ds.image_path(it.id)))
        if img is None:
            continue
        raw = model.boxes(img, conf=0.2)
        unsure = sum(1 for _, _, s in raw if s < 0.55)
        boxes = [Box(c, [round(v, 1) for v in b], "model", round(s, 3)) for c, b, s in raw if s >= 0.35]
        missed = any(not _covers(boxes, a["x"], a["y"], a["kind"], pad=4.0 if a["kind"] == "body" else 10.0)
                     for a in it.anchors)
        base = {"hit": 1.0, "fire": 0.6, "idle": 0.6}.get(it.kind, 0.6)
        it.priority = round(base + min(2.0, 0.5 * unsure) + (1.5 if missed else 0.0) + _jitter(it.id), 4)
        if untouched:
            it.boxes, it.draft = list(boxes), list(boxes)
        ds.save(it)
        n += 1
    return n


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--fresh", action="store_true", help="start from the general base model, not the last trained one")
    ap.add_argument("--out", default="", help="model folder (default: the app's)")
    args = ap.parse_args(argv)

    from ow_aim.analysis.enemy_model import EnemyModel, input_size_for, models_dir
    from ow_aim.training.dataset import Dataset
    from ow_aim.training.evaluate import (
        anchor_eval,
        anchor_items,
        evaluate,
        model_by_item,
        model_score,
        model_predict,
        outline_by_video,
        outline_predict,
        should_use,
    )

    t0 = time.time()
    ds = Dataset()
    out_dir = Path(args.out) if args.out else models_dir()
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    emit(stage="prepare", message="학습 자료 정리 중…")
    train, val = write_labels(ds)
    if len(train) < 20:
        emit(stage="error", message=f"확인한 장면이 너무 적어요 ({len(train)}장). 최소 50장은 확인해 주세요.")
        return 2
    if len(val) < 5:  # too few held out: score on the training frames (optimistic, said so in the result)
        val_list, val_note = train, "train"
    else:
        val_list, val_note = val, "held_out"
    (work / "train.txt").write_text("\n".join(train), encoding="utf-8")
    (work / "val.txt").write_text("\n".join(val_list), encoding="utf-8")
    (work / "data.yaml").write_text(
        f"path: {work.as_posix()}\ntrain: {(work / 'train.txt').as_posix()}\nval: {(work / 'val.txt').as_posix()}\n"
        "names:\n  0: body\n  1: head\n", encoding="utf-8")

    os.chdir(work)  # pretrained weights and run folders land here, not in the project
    from ultralytics import YOLO, settings

    settings.update({"sync": False, "weights_dir": str(work / "weights"), "runs_dir": str(work / "runs")})
    warm = None if args.fresh or args.base != BASE_MODEL else previous_weights(out_dir)
    base = str(warm) if warm else args.base
    epochs = args.epochs or (warm_epochs(len(train)) if warm else auto_epochs(len(train)))
    patience = 15 if warm else max(20, epochs // 4)
    emit(stage="train", epoch=0, epochs=epochs, train=len(train), val=len(val),
         message="이전 모델에서 이어서 학습…" if warm else "학습 시작…")
    model = YOLO(base)

    def on_epoch(trainer) -> None:
        m = trainer.metrics or {}
        ep = min(int(trainer.epoch) + 1, int(trainer.epochs))
        emit(stage="train", epoch=ep, epochs=int(trainer.epochs),
             map50=round(float(m.get("metrics/mAP50(B)", 0) or 0), 3),
             message=f"학습 중… {ep}/{int(trainer.epochs)}회")

    model.add_callback("on_fit_epoch_end", on_epoch)
    model.train(
        data=str(work / "data.yaml"), epochs=epochs, imgsz=args.imgsz, batch=args.batch, device=0, workers=2,
        project=str(work / "runs"), name="enemy", exist_ok=True, patience=patience, plots=False,
        verbose=False, seed=0, deterministic=False,
        # colours matter (red outline = enemy, blue = ally): barely touch hue / saturation
        hsv_h=0.0, hsv_s=0.25, hsv_v=0.3, fliplr=0.5, degrees=0.0, translate=0.1, scale=0.4, mosaic=1.0,
        close_mosaic=max(5, epochs // 10),
    )
    best = Path(model.trainer.best)
    emit(stage="export", message="분석용 모델로 바꾸는 중…")
    h, w = input_size_for(args.imgsz, ASPECT)
    onnx = Path(YOLO(str(best)).export(format="onnx", imgsz=[h, w], dynamic=False, simplify=True))
    tscript = Path(YOLO(str(best)).export(format="torchscript", imgsz=[h, w]))

    # install: keep the previous model as a backup
    target = out_dir / "enemy.onnx"
    for name in ("enemy.onnx", "enemy.torchscript", "enemy.json"):
        if (out_dir / name).exists():
            shutil.copy2(out_dir / name, out_dir / name.replace("enemy", "enemy_prev", 1))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(best, out_dir / f"enemy_{stamp}.pt")
    for src, name in ((tscript, "enemy.torchscript"), (onnx, "enemy.onnx")):  # .onnx last: it marks "installed"
        tmp = out_dir / (name + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, out_dir / name)

    emit(stage="evaluate", message="새 모델 점수 매기는 중…")
    try:
        from ow_aim.analysis.enemy_model import TorchEnemyModel

        m = TorchEnemyModel(out_dir / "enemy.torchscript")
    except Exception:  # noqa: BLE001 - no card: the CPU version gives the same boxes, just slower
        m = EnemyModel(target, threads=max(1, (os.cpu_count() or 4) // 2))
    items = [i for i in ds.items() if i.status == "done" and (i.is_val or val_note == "train")]
    ev_model = evaluate(ds, model_predict(m), items)
    ev_outline = evaluate(ds, outline_predict, items)
    hits = anchor_items(ds)
    info = {
        "created": stamp, "base": Path(base).name, "continued": bool(warm), "imgsz": args.imgsz, "input": [h, w],
        "epochs": epochs,
        "train_frames": len(train), "val_frames": len(val), "scored_on": val_note,
        "eval": {"model": ev_model, "outline": ev_outline},
        "anchor_eval": {"model": anchor_eval(ds, model_by_item(m), hits),
                        "outline": anchor_eval(ds, outline_by_video(), hits)},
        "seconds": round(time.time() - t0),
    }
    info["use"] = should_use(info)
    # the model it replaces, scored on the same frames: keep whichever is better
    prev_ts = out_dir / "enemy_prev.torchscript"
    if prev_ts.exists():
        emit(stage="evaluate", message="이전 모델과 비교하는 중…")
        try:
            try:
                from ow_aim.analysis.enemy_model import TorchEnemyModel

                pm = TorchEnemyModel(prev_ts)
            except Exception:  # noqa: BLE001
                pm = EnemyModel(out_dir / "enemy_prev.onnx", threads=max(1, (os.cpu_count() or 4) // 2))
            prev_a, prev_e = anchor_eval(ds, model_by_item(pm), hits), evaluate(ds, model_predict(pm), items)
            info["previous"] = {"score": round(model_score(prev_a, prev_e), 4),
                                "new_score": round(model_score(info["anchor_eval"]["model"], ev_model), 4)}
        except Exception as e:  # noqa: BLE001 - can't compare: keep the new one
            info["previous"] = {"error": str(e)[:200]}
        p = info["previous"]
        if p.get("score") is not None and p["new_score"] < p["score"] - 0.02:
            for name in ("enemy.torchscript", "enemy.json", "enemy.onnx"):  # .onnx last: it marks "installed"
                tmp = out_dir / (name + ".tmp")
                shutil.copy2(out_dir / name.replace("enemy", "enemy_prev", 1), tmp)
                os.replace(tmp, out_dir / name)
            emit(stage="done", message="이전 모델이 더 나아서 그대로 둬요", info=info, kept_previous=True, refreshed=0)
            return 0
    (out_dir / "enemy.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    emit(stage="reprioritise", message="아직 확인 안 한 장면에 새 모델 결과 채우는 중…")
    n = reprioritise(ds, m)
    emit(stage="done", message="학습 완료", info=info, refreshed=n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
