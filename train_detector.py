#!/usr/bin/env python3
"""Teach the car detector from the boxes you drew in Review Flagged.

Every time you press "Save boxes" under "✎ Box the cars…", that video frame
and your boxes are saved in YOLO's training format, in a "training_labels"
folder next to the video's spreadsheet. This script gathers those frames from
every video, fine-tunes a copy of yolov8s on them, and checks the new model
against the original on frames it did NOT train on. Only when the new model
finds more of your boxed vehicles is it installed as
custom_models/my_intersections.pt, which the app offers as the model
"custom (trained on your boxes)".

    uv run --no-dev train_detector.py --status     # how many frames so far
    uv run --no-dev train_detector.py              # train and compare
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
# Where the list of folders, training runs and the trained model live.
# OTVISION_TRAIN_HOME moves them elsewhere (used for testing).
HOME = Path(os.environ.get("OTVISION_TRAIN_HOME", SCRIPT_DIR))
INDEX_PATH = HOME / "training_labels_index.json"
LAST_RUN_PATH = HOME / "last_run.json"
RUNS_DIR = HOME / "training_runs"
MODELS_DIR = HOME / "custom_models"
CUSTOM_MODEL = MODELS_DIR / "my_intersections.pt"
MODEL_INFO = MODELS_DIR / "model_info.json"
BASE_WEIGHTS = SCRIPT_DIR / "yolov8s.pt"

MIN_FRAMES = 20          # below this, training is refused
GOOD_FRAMES = 60         # from here on, training usually pays off
VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck (COCO ids)


# ----------------------------------------------------------------- finding
def register(folder: Path) -> None:
    """Remember a training_labels folder (called by the app on Save boxes)."""
    folders = _load_index()
    s = str(Path(folder).resolve())
    if s not in folders:
        folders.append(s)
        INDEX_PATH.write_text(json.dumps({"folders": folders}, indent=1))


def _load_index() -> list[str]:
    try:
        return list(json.loads(INDEX_PATH.read_text()).get("folders", []))
    except Exception:  # noqa: BLE001
        return []


def find_label_folders() -> list[Path]:
    candidates = [Path(p) for p in _load_index()]
    # Also look next to the most recent run's spreadsheets, in case boxes
    # were saved before the app kept a list.
    try:
        for p in json.loads(LAST_RUN_PATH.read_text()).get("data_files", []):
            candidates.append(Path(p).parent / "training_labels")
    except Exception:  # noqa: BLE001
        pass
    seen, out = set(), []
    for c in candidates:
        c = c.resolve()
        if c not in seen and (c / "labels").is_dir() and (c / "images").is_dir():
            seen.add(c)
            out.append(c)
    return out


def collect_frames() -> list[tuple[Path, Path]]:
    """(image, label) pairs of every saved frame."""
    pairs = []
    for folder in find_label_folders():
        for label in sorted((folder / "labels").glob("*.txt")):
            image = folder / "images" / f"{label.stem}.jpg"
            if image.exists():
                pairs.append((image, label))
    return pairs


def _read_boxes(label: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for line in label.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:
            boxes.append((int(parts[0]), *map(float, parts[1:])))
    return boxes


def status() -> dict:
    pairs = collect_frames()
    boxes = sum(len(_read_boxes(lbl)) for _, lbl in pairs)
    videos = {img.stem.rsplit("_f", 1)[0] for img, _ in pairs}
    info = {}
    try:
        info = json.loads(MODEL_INFO.read_text())
    except Exception:  # noqa: BLE001
        pass
    trained_on = info.get("frames", 0)
    return {"frames": len(pairs), "boxes": boxes, "videos": len(videos),
            "folders": [str(f) for f in find_label_folders()],
            "has_model": CUSTOM_MODEL.exists(), "trained_on": trained_on,
            "new_since": len(pairs) - trained_on if CUSTOM_MODEL.exists() else len(pairs)}


def advice(s: dict) -> str:
    n = s["frames"]
    if n < MIN_FRAMES:
        return (f"You have {n} boxed frame(s). Box at least {MIN_FRAMES} (ideally {GOOD_FRAMES}+) "
                "before training; with fewer, the model can't learn much.")
    if s["has_model"] and s["new_since"] < 20:
        return (f"You have {n} boxed frames, {s['new_since']} new since the last training. "
                "Training again helps most once about 20 or more new frames are boxed.")
    if n < GOOD_FRAMES:
        return (f"You have {n} boxed frames. Training can work now, but {GOOD_FRAMES} or more "
                "usually gives a clearer improvement.")
    return f"You have {n} boxed frames from {s['videos']} video(s). That's enough to train."


# ----------------------------------------------------------------- scoring
def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def score(weights: str, pairs: list[tuple[Path, Path]], conf: float, imgsz: int, device) -> dict:
    """Of the vehicles you boxed in these frames, how many the model finds
    (overlap ≥ 50%, any vehicle type), and how many extra boxes it adds
    where you drew none. Same confidence the app uses when counting."""
    from ultralytics import YOLO

    model = YOLO(weights)
    found = total = extra = 0
    for image, label in pairs:
        gt = [(xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)
              for c, xc, yc, w, h in _read_boxes(label) if c in VEHICLE_CLASSES]
        res = model.predict(str(image), conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        pred = [tuple(b) for b, c in zip(res.boxes.xyxyn.tolist(), res.boxes.cls.tolist())
                if int(c) in VEHICLE_CLASSES]
        used = set()
        for g in gt:
            best, best_j = 0.0, None
            for j, p in enumerate(pred):
                if j not in used and (v := _iou(g, p)) > best:
                    best, best_j = v, j
            if best >= 0.5:
                used.add(best_j)
                found += 1
        total += len(gt)
        extra += len(pred) - len(used)
    return {"found": found, "total": total, "extra": extra,
            "pct": 100.0 * found / total if total else 0.0}


# ----------------------------------------------------------------- training
def _device():
    import torch

    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_dataset(pairs, out: Path) -> tuple[Path, list, list]:
    """Hold back every 5th frame (at least 3) as a test set the model never
    trains on, spread across videos."""
    from ultralytics import YOLO

    pairs = sorted(pairs, key=lambda p: p[0].name)
    n_val = max(3, len(pairs) // 5)
    step = len(pairs) / n_val
    val_idx = {int(i * step + step / 2) for i in range(n_val)}
    val = [p for i, p in enumerate(pairs) if i in val_idx]
    train = [p for i, p in enumerate(pairs) if i not in val_idx]
    for split, items in (("train", train), ("val", val)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for image, label in items:
            # Two videos could share a frame name; prefix with the folder.
            tag = f"{zlib.crc32(str(image.parent.parent).encode()) % 10**6:06d}_{image.stem}"
            os.symlink(image, out / "images" / split / f"{tag}.jpg")
            shutil.copy(label, out / "labels" / split / f"{tag}.txt")
    # Keep all 80 COCO names so class numbers (car = 2, …) stay the same
    # and the rest of the program needs no change.
    names = YOLO(str(BASE_WEIGHTS) if BASE_WEIGHTS.exists() else "yolov8s.pt").names
    yaml = out / "data.yaml"
    yaml.write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {json.dumps(names[i])}\n" for i in sorted(names))
    )
    return yaml, train, val


def train(epochs: int, imgsz: int, conf: float, force: bool) -> int:
    s = status()
    print(advice(s), flush=True)
    if s["frames"] < MIN_FRAMES and not force:
        return 2
    pairs = collect_frames()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / stamp
    yaml, train_pairs, val_pairs = build_dataset(pairs, run_dir / "dataset")
    print(f"Training on {len(train_pairs)} frames; keeping {len(val_pairs)} aside to test.", flush=True)

    device = _device()
    from ultralytics import YOLO

    base = str(BASE_WEIGHTS) if BASE_WEIGHTS.exists() else "yolov8s.pt"
    t0 = time.time()
    model = YOLO(base)
    model.train(
        data=str(yaml), epochs=epochs, imgsz=imgsz, batch=8, device=device,
        project=str(run_dir), name="train", exist_ok=True,
        # Small data set: start from yolov8s, keep its first layers fixed and
        # learn gently, so it adapts to these cameras without forgetting
        # what a car looks like.
        freeze=10, lr0=0.002, lrf=0.1, warmup_epochs=1, patience=15,
        workers=0, plots=False, verbose=False, seed=0,
    )
    best = run_dir / "train" / "weights" / "best.pt"
    print(f"Training took {(time.time() - t0) / 60:.1f} min.", flush=True)

    print("Testing both models on the frames held aside…", flush=True)
    before = score(base, val_pairs, conf, imgsz, device)
    after = score(str(best), val_pairs, conf, imgsz, device)
    current = None
    if CUSTOM_MODEL.exists():
        current = score(str(CUSTOM_MODEL), val_pairs, conf, imgsz, device)

    def line(name, r):
        return (f"  {name}: found {r['found']} of {r['total']} boxed vehicles ({r['pct']:.0f}%), "
                f"{r['extra']} extra box(es) where you drew none")

    print(line("Original yolov8s", before), flush=True)
    if current:
        print(line("Your previous trained model", current), flush=True)
    print(line("Newly trained model", after), flush=True)

    rival = current if current and current["pct"] > before["pct"] else before
    better = after["found"] > rival["found"] and after["extra"] <= rival["extra"] + max(2, rival["total"] // 10)
    result = {"trained": stamp, "frames": len(pairs), "train_frames": len(train_pairs),
              "test_frames": len(val_pairs), "original": before, "new": after,
              "previous": current, "installed": better, "imgsz": imgsz}
    (run_dir / "result.json").write_text(json.dumps(result, indent=1))
    if better:
        MODELS_DIR.mkdir(exist_ok=True)
        if CUSTOM_MODEL.exists():
            shutil.copy(CUSTOM_MODEL, MODELS_DIR / "my_intersections_previous.pt")
        shutil.copy(best, CUSTOM_MODEL)
        MODEL_INFO.write_text(json.dumps(result, indent=1))
        print(f"RESULT: Better. Installed as {CUSTOM_MODEL.name}. Pick "
              "\"custom (trained on your boxes)\" as the Model to use it.", flush=True)
    else:
        print("RESULT: Not better than what you have, so nothing was changed. "
              "Boxing more frames (especially ones with missed cars) should help.", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true", help="only report how many frames are boxed")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640, help="match the Image size used when processing")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--force", action="store_true", help=f"train even with fewer than {MIN_FRAMES} frames")
    args = ap.parse_args()
    if args.status:
        s = status()
        print(json.dumps(s, indent=1))
        print(advice(s))
        return 0
    random.seed(0)
    return train(args.epochs, args.imgsz, args.conf, args.force)


if __name__ == "__main__":
    sys.exit(main())
