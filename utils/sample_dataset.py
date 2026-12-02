"""Sample / test dataset generator (synthetic images, no external data needed).

Usage:  python -m utils.sample_dataset OUTPUT_DIR [--seg] [--no-errors]
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

COLORS = [(220, 60, 60), (60, 160, 220), (80, 200, 100), (230, 190, 50)]


def make_image(path: Path, seed: int, size=(320, 240), draw=None) -> List[tuple]:
    """Write a synthetic image with random coloured shapes; returns [(cls, x0,y0,x1,y1)] normalised."""
    rng = random.Random(seed)
    w, h = size
    img = np.full((h, w, 3), rng.randint(40, 120), np.uint8)
    img[:, :, 1] = (np.linspace(30, 160, w, dtype=np.uint8)[None, :] + rng.randint(0, 50)) % 255
    boxes = []
    for _ in range(rng.randint(1, 3)):
        c = rng.randrange(len(COLORS))
        bw, bh = rng.randint(w // 8, w // 3), rng.randint(h // 8, h // 3)
        x0, y0 = rng.randint(0, w - bw), rng.randint(0, h - bh)
        cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), COLORS[c], -1)
        boxes.append((c, x0 / w, y0 / h, (x0 + bw) / w, (y0 + bh) / h))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(path.suffix or ".jpg", img)[1].tofile(str(path))
    return boxes


def det_line(b) -> str:
    c, x0, y0, x1, y1 = b
    return f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"


def seg_line(b) -> str:
    c, x0, y0, x1, y1 = b
    mx = (x0 + x1) / 2
    pts = [(mx, y0), (x1, (y0 + y1) / 2), (mx, y1), (x0, (y0 + y1) / 2)]   # diamond
    return f"{c} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)


def generate(out: Path, segmentation: bool = False, errors: bool = True,
             per_split=(12, 4, 4), names=("red", "blue", "green", "yellow")) -> Path:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    seed = 0
    fn = seg_line if segmentation else det_line
    for split, n in zip(("train", "val", "test"), per_split):
        for i in range(n):
            seed += 1
            ip = out / "images" / split / f"{split}_{i:03d}.jpg"
            boxes = make_image(ip, seed)
            lp = out / "labels" / split / f"{split}_{i:03d}.txt"
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text("\n".join(fn(b) for b in boxes) + "\n")
    if errors:
        tl = out / "labels" / "train"
        ti = out / "images" / "train"
        (tl / "train_000.txt").write_text("9 0.5 0.5 0.2 0.2\n")                     # class out of range
        (tl / "train_001.txt").write_text(("0 0.95 0.5 0.3 0.3\n" if not segmentation
                                           else "0 0.1 0.1 1.4 0.2 0.5 0.9\n"))      # outside image
        (tl / "train_002.txt").write_text("")                                         # empty label
        (tl / "train_003.txt").unlink()                                               # missing label
        (tl / "train_004.txt").write_text("0 0.5 abc 0.2 0.2\n")                      # malformed
        (tl / "orphan_label.txt").write_text("0 0.5 0.5 0.2 0.2\n")                   # label w/o image
        shutil.copy(ti / "train_005.jpg", ti / "train_005_copy.jpg")                  # exact duplicate
        (tl / "train_005_copy.txt").write_text((tl / "train_005.txt").read_text())
        (ti / "train_006.jpg").write_bytes(b"not an image")                           # unreadable
        (tl / "train_007.txt").write_text("0 0.5 0.5 0.0 0.2\n" if not segmentation
                                          else "0 0.1 0.1 0.2 0.2\n")                 # zero size / few points
    import yaml
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": ".", "train": "images/train", "val": "images/val", "test": "images/test",
        "nc": len(names), "names": list(names)}))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("output")
    ap.add_argument("--seg", action="store_true", help="generate segmentation labels")
    ap.add_argument("--no-errors", action="store_true", help="generate a clean dataset")
    a = ap.parse_args()
    print("Sample dataset written to", generate(Path(a.output), a.seg, not a.no_errors))
