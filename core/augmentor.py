"""Data augmentation engine powered by Albumentations with bbox & mask/polygon sync."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import albumentations as A
import cv2
import numpy as np
from PIL import Image

from core.pipeline_manager import workspace_subdirs
from models.annotation import Annotation
from models.dataset import AugmentedRecord, Dataset, ImageRecord
from utils.file_utils import CancelFlag, ProgressFn


@dataclass(frozen=True)
class AugMethodSpec:
    name: str
    label: str
    category: str
    default_p: float = 0.5
    geometric: bool = False


AUG_METHODS: List[AugMethodSpec] = [
    # Geometric
    AugMethodSpec("hflip", "Horizontal Flip", "Geometric Augmentation", 0.5, True),
    AugMethodSpec("vflip", "Vertical Flip", "Geometric Augmentation", 0.3, True),
    AugMethodSpec("random_rotate", "Random Rotation", "Geometric Augmentation", 0.5, True),
    AugMethodSpec("random_crop", "Random Crop", "Geometric Augmentation", 0.4, True),
    AugMethodSpec("random_resized_crop", "Random Resized Crop", "Geometric Augmentation", 0.4, True),
    AugMethodSpec("shift", "Shift", "Geometric Augmentation", 0.4, True),
    AugMethodSpec("scale", "Scale", "Geometric Augmentation", 0.4, True),
    AugMethodSpec("rotate", "Rotate", "Geometric Augmentation", 0.5, True),
    AugMethodSpec("affine", "Affine Transformation", "Geometric Augmentation", 0.4, True),
    AugMethodSpec("perspective", "Perspective Transformation", "Geometric Augmentation", 0.3, True),
    # Color
    AugMethodSpec("brightness", "Random Brightness", "Color Augmentation", 0.5, False),
    AugMethodSpec("contrast", "Random Contrast", "Color Augmentation", 0.5, False),
    AugMethodSpec("hsv", "Hue Saturation Value", "Color Augmentation", 0.5, False),
    AugMethodSpec("rgb_shift", "RGB Shift", "Color Augmentation", 0.4, False),
    AugMethodSpec("color_jitter", "Color Jitter", "Color Augmentation", 0.5, False),
    AugMethodSpec("random_gamma", "Random Gamma", "Color Augmentation", 0.4, False),
    AugMethodSpec("grayscale", "Grayscale", "Color Augmentation", 0.2, False),
    # Noise & Blur
    AugMethodSpec("gauss_noise", "Gaussian Noise", "Noise and Blur", 0.4, False),
    AugMethodSpec("iso_noise", "ISO Noise", "Noise and Blur", 0.3, False),
    AugMethodSpec("gauss_blur", "Gaussian Blur", "Noise and Blur", 0.4, False),
    AugMethodSpec("motion_blur", "Motion Blur", "Noise and Blur", 0.3, False),
    AugMethodSpec("median_blur", "Median Blur", "Noise and Blur", 0.3, False),
    AugMethodSpec("defocus", "Defocus Blur", "Noise and Blur", 0.3, False),
    # Advanced
    AugMethodSpec("cutout", "Coarse Dropout / Cutout", "Advanced Augmentation", 0.4, False),
    AugMethodSpec("mixup", "MixUp", "Advanced Augmentation", 0.3, False),
    AugMethodSpec("cutmix", "CutMix", "Advanced Augmentation", 0.3, True),
    AugMethodSpec("mosaic", "Mosaic (2x2)", "Advanced Augmentation", 0.3, True),
    AugMethodSpec("copy_paste", "Copy-Paste", "Advanced Augmentation", 0.3, True),
]

AUG_BY_NAME: Dict[str, AugMethodSpec] = {m.name: m for m in AUG_METHODS}


@dataclass
class AugSelection:
    enabled: bool = False
    probability: float = 0.5


@dataclass
class AugmentationConfig:
    methods: Dict[str, AugSelection] = field(default_factory=dict)
    intensity: float = 0.5          # 0.1 .. 1.0
    copies_per_image: int = 2
    train_only: bool = True
    seed: int = 42

    def to_dict(self) -> dict:
        return {
            "intensity": self.intensity,
            "copies_per_image": self.copies_per_image,
            "train_only": self.train_only,
            "seed": self.seed,
            "methods": {
                k: {"enabled": v.enabled, "probability": v.probability}
                for k, v in self.methods.items() if v.enabled
            },
        }


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


def _build_albumentations_transforms(cfg: AugmentationConfig, h: int, w: int) -> List[A.BasicTransform]:
    s = max(0.1, min(1.0, float(cfg.intensity)))
    ts: List[A.BasicTransform] = []
    min_side = max(16, min(h, w))
    crop_h = max(16, int(round(h * (1.0 - 0.35 * s))))
    crop_w = max(16, int(round(w * (1.0 - 0.35 * s))))

    for name, sel in cfg.methods.items():
        if not sel.enabled or sel.probability <= 0:
            continue
        p = max(0.0, min(1.0, float(sel.probability)))
        if name == "hflip":
            ts.append(A.HorizontalFlip(p=p))
        elif name == "vflip":
            ts.append(A.VerticalFlip(p=p))
        elif name in ("random_rotate", "rotate"):
            ts.append(A.Rotate(limit=int(round(45 * s)), border_mode=cv2.BORDER_CONSTANT, p=p))
        elif name == "random_crop":
            ts.append(A.RandomCrop(height=min(h, crop_h), width=min(w, crop_w), p=p))
        elif name == "random_resized_crop":
            ts.append(A.RandomResizedCrop(size=(h, w), scale=(max(0.4, 1.0 - 0.5 * s), 1.0), p=p))
        elif name == "shift":
            ts.append(A.Affine(translate_percent=(-0.15 * s, 0.15 * s), p=p))
        elif name == "scale":
            ts.append(A.Affine(scale=(max(0.5, 1.0 - 0.3 * s), 1.0 + 0.3 * s), p=p))
        elif name == "affine":
            ts.append(A.Affine(scale=(1.0 - 0.2 * s, 1.0 + 0.2 * s),
                               translate_percent=(-0.1 * s, 0.1 * s),
                               rotate=(-25 * s, 25 * s), shear=(-15 * s, 15 * s), p=p))
        elif name == "perspective":
            ts.append(A.Perspective(scale=(0.02, 0.12 * s), p=p))
        elif name == "brightness":
            ts.append(A.RandomBrightnessContrast(brightness_limit=0.35 * s, contrast_limit=0.0, p=p))
        elif name == "contrast":
            ts.append(A.RandomBrightnessContrast(brightness_limit=0.0, contrast_limit=0.35 * s, p=p))
        elif name == "hsv":
            ts.append(A.HueSaturationValue(
                hue_shift_limit=int(25 * s), sat_shift_limit=int(40 * s), val_shift_limit=int(30 * s), p=p))
        elif name == "rgb_shift":
            lim = int(35 * s)
            ts.append(A.RGBShift(r_shift_limit=lim, g_shift_limit=lim, b_shift_limit=lim, p=p))
        elif name == "color_jitter":
            ts.append(A.ColorJitter(brightness=0.3 * s, contrast=0.3 * s, saturation=0.3 * s, hue=0.1 * s, p=p))
        elif name == "random_gamma":
            lo, hi = max(40, int(100 - 40 * s)), int(100 + 50 * s)
            ts.append(A.RandomGamma(gamma_limit=(lo, hi), p=p))
        elif name == "grayscale":
            ts.append(A.ToGray(p=p))
        elif name == "gauss_noise":
            ts.append(A.GaussNoise(std_range=(0.02, 0.12 * s), p=p))
        elif name == "iso_noise":
            ts.append(A.ISONoise(color_shift=(0.01, 0.08 * s), intensity=(0.1, 0.6 * s), p=p))
        elif name == "gauss_blur":
            k = max(3, int(round(3 + 6 * s)) | 1)
            ts.append(A.GaussianBlur(blur_limit=(3, k), p=p))
        elif name == "motion_blur":
            k = max(3, int(round(3 + 8 * s)) | 1)
            ts.append(A.MotionBlur(blur_limit=(3, k), p=p))
        elif name == "median_blur":
            k = max(3, int(round(3 + 4 * s)) | 1)
            ts.append(A.MedianBlur(blur_limit=k, p=p))
        elif name == "defocus":
            r = max(3, int(round(3 + 4 * s)) | 1)
            ts.append(A.Defocus(radius=(3, r), p=p))
        elif name == "cutout":
            hole = max(8, int(min_side * 0.18 * s))
            ts.append(A.CoarseDropout(num_holes_range=(1, max(2, int(6 * s))),
                                      hole_height_range=(4, hole), hole_width_range=(4, hole), p=p))
    return ts


def _valid_yolo_bboxes(anns: Sequence[Annotation]) -> Tuple[List[List[float]], List[int]]:
    boxes, labels = [], []
    for a in anns:
        if a.kind == "bbox" and a.finite and len(a.coords) == 4:
            xc, yc, w, h = a.coords
            if 0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1:
                boxes.append([xc, yc, w, h])
                labels.append(a.class_id)
    return boxes, labels


def _polygon_to_mask(ann: Annotation, h: int, w: int) -> Optional[np.ndarray]:
    if ann.kind != "polygon" or not ann.finite or len(ann.coords) < 6:
        return None
    pts = np.array(ann.points(), dtype=np.float32)
    pts[:, 0] *= w
    pts[:, 1] *= h
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask if mask.any() else None


def _mask_to_polygon_ann(mask: np.ndarray, class_id: int, line_no: int) -> Optional[Annotation]:
    h, w = mask.shape[:2]
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 4.0 or len(cnt) < 3:
        return None
    eps = 0.005 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, eps, True)
    if len(approx) < 3:
        approx = cnt
    flat: List[float] = []
    for pt in approx.reshape(-1, 2):
        flat.extend([float(np.clip(pt[0] / w, 0.0, 1.0)), float(np.clip(pt[1] / h, 0.0, 1.0))])
    return Annotation(class_id=class_id, kind="polygon", coords=flat, line_number=line_no)


def _apply_albumentations_once(img: np.ndarray, anns: Sequence[Annotation],
                               cfg: AugmentationConfig) -> Tuple[np.ndarray, List[Annotation]]:
    h, w = img.shape[:2]
    ts = _build_albumentations_transforms(cfg, h, w)
    if not ts:
        return img.copy(), [a.copy() for a in anns]

    bbox_anns = [a for a in anns if a.kind == "bbox"]
    poly_anns = [a for a in anns if a.kind == "polygon"]
    boxes, box_labels = _valid_yolo_bboxes(bbox_anns)
    masks: List[np.ndarray] = []
    mask_classes: List[int] = []
    for a in poly_anns:
        m = _polygon_to_mask(a, h, w)
        if m is not None:
            masks.append(m)
            mask_classes.append(a.class_id)

    kwargs: dict = {}
    if boxes:
        compose = A.Compose(
            ts,
            bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.2, clip=True),
        )
        kwargs["bboxes"] = boxes
        kwargs["class_labels"] = box_labels
    else:
        compose = A.Compose(ts)

    if masks:
        kwargs["masks"] = masks

    res = compose(image=img, **kwargs)
    out_img = res["image"]
    out_anns: List[Annotation] = []
    ln = 1
    if boxes:
        for b, cid in zip(res.get("bboxes", []), res.get("class_labels", [])):
            out_anns.append(Annotation(class_id=int(cid), kind="bbox",
                                       coords=[float(x) for x in b[:4]], line_number=ln))
            ln += 1
    if masks:
        for m, cid in zip(res.get("masks", []), mask_classes):
            pa = _mask_to_polygon_ann(m, cid, ln)
            if pa is not None:
                out_anns.append(pa)
                ln += 1
    return out_img, out_anns


# ---- Multi-image advanced augmentations (MixUp, CutMix, Mosaic, Copy-Paste) ----
def _shift_scale_ann(ann: Annotation, sx: float, sy: float, ox: float, oy: float) -> Optional[Annotation]:
    out = ann.copy()
    if ann.kind == "bbox" and len(ann.coords) == 4:
        xc, yc, bw, bh = ann.coords
        out.coords = [
            float(np.clip(xc * sx + ox, 0.0, 1.0)),
            float(np.clip(yc * sy + oy, 0.0, 1.0)),
            float(np.clip(bw * sx, 0.0, 1.0)),
            float(np.clip(bh * sy, 0.0, 1.0)),
        ]
        return out if out.coords[2] > 1e-4 and out.coords[3] > 1e-4 else None
    if ann.kind == "polygon" and len(ann.coords) >= 6:
        pts = ann.points()
        flat: List[float] = []
        for x, y in pts:
            flat.extend([float(np.clip(x * sx + ox, 0.0, 1.0)), float(np.clip(y * sy + oy, 0.0, 1.0))])
        out.coords = flat
        return out
    return None


def _apply_mixup(img1: np.ndarray, anns1: List[Annotation],
                 img2: np.ndarray, anns2: List[Annotation], rng: random.Random) -> Tuple[np.ndarray, List[Annotation]]:
    h, w = img1.shape[:2]
    img2_r = cv2.resize(img2, (w, h))
    lam = rng.uniform(0.35, 0.65)
    blended = np.clip(img1.astype(np.float32) * lam + img2_r.astype(np.float32) * (1.0 - lam), 0, 255).astype(np.uint8)
    merged = [a.copy() for a in anns1] + [a.copy() for a in anns2]
    for i, a in enumerate(merged, 1):
        a.line_number = i
    return blended, merged


def _apply_cutmix(img1: np.ndarray, anns1: List[Annotation],
                  img2: np.ndarray, anns2: List[Annotation], rng: random.Random) -> Tuple[np.ndarray, List[Annotation]]:
    h, w = img1.shape[:2]
    img2_r = cv2.resize(img2, (w, h))
    pw, ph = max(16, int(w * rng.uniform(0.25, 0.5))), max(16, int(h * rng.uniform(0.25, 0.5)))
    x0, y0 = rng.randint(0, max(0, w - pw)), rng.randint(0, max(0, h - ph))
    out = img1.copy()
    out[y0:y0 + ph, x0:x0 + pw] = img2_r[y0:y0 + ph, x0:x0 + pw]
    rx0, ry0, rx1, ry1 = x0 / w, y0 / h, (x0 + pw) / w, (y0 + ph) / h
    kept: List[Annotation] = []
    for a in anns1:
        bx0, by0, bx1, by1 = a.bbox_xyxy()
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        if not (rx0 <= cx <= rx1 and ry0 <= cy <= ry1):
            kept.append(a.copy())
    for a in anns2:
        bx0, by0, bx1, by1 = a.bbox_xyxy()
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
            kept.append(a.copy())
    for i, a in enumerate(kept, 1):
        a.line_number = i
    return out, kept


def _apply_mosaic(items: List[Tuple[np.ndarray, List[Annotation]]],
                  h: int, w: int) -> Tuple[np.ndarray, List[Annotation]]:
    canvas = np.full((h, w, 3), 114, dtype=np.uint8)
    qw, qh = w // 2, h // 2
    offsets = [(0, 0), (qw, 0), (0, qh), (qw, qh)]
    out_anns: List[Annotation] = []
    for (img, anns), (ox_px, oy_px) in zip(items[:4], offsets):
        tile = cv2.resize(img, (qw, qh))
        canvas[oy_px:oy_px + qh, ox_px:ox_px + qw] = tile
        ox, oy = ox_px / w, oy_px / h
        sx, sy = qw / w, qh / h
        for a in anns:
            sa = _shift_scale_ann(a, sx, sy, ox, oy)
            if sa is not None:
                out_anns.append(sa)
    for i, a in enumerate(out_anns, 1):
        a.line_number = i
    return canvas, out_anns


def _apply_copy_paste(img1: np.ndarray, anns1: List[Annotation],
                      img2: np.ndarray, anns2: List[Annotation], rng: random.Random) -> Tuple[np.ndarray, List[Annotation]]:
    if not anns2:
        return img1.copy(), [a.copy() for a in anns1]
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    src_ann = rng.choice(anns2)
    x0, y0, x1, y1 = src_ann.bbox_xyxy()
    px0, py0 = max(0, int(x0 * w2)), max(0, int(y0 * h2))
    px1, py1 = min(w2, int(x1 * w2)), min(h2, int(y1 * h2))
    pw, ph = px1 - px0, py1 - py0
    if pw < 4 or ph < 4 or pw >= w1 or ph >= h1:
        return img1.copy(), [a.copy() for a in anns1]
    patch = img2[py0:py1, px0:px1]
    dx = rng.randint(0, max(0, w1 - pw))
    dy = rng.randint(0, max(0, h1 - ph))
    out = img1.copy()
    out[dy:dy + ph, dx:dx + pw] = patch
    pasted = _shift_scale_ann(
        src_ann,
        sx=(w2 / w1) if w2 else 1.0,
        sy=(h2 / h1) if h2 else 1.0,
        ox=(dx / w1) - (px0 / w2) * (w2 / w1),
        oy=(dy / h1) - (py0 / h2) * (h2 / h1),
    )
    out_anns = [a.copy() for a in anns1]
    if pasted is not None:
        out_anns.append(pasted)
    for i, a in enumerate(out_anns, 1):
        a.line_number = i
    return out, out_anns


def augment_sample(rec: ImageRecord, dataset: Dataset, cfg: AugmentationConfig,
                   pool: Sequence[ImageRecord], rng: random.Random) -> Tuple[np.ndarray, List[Annotation], List[str]]:
    """Generate one augmented image + aligned annotations for a single record."""
    if not rec.image_path:
        raise ValueError("Record has no image")
    # Use preprocessed image if available so preprocessing -> augmentation chains cleanly
    if rec.key in dataset.processed:
        pr = dataset.processed[rec.key]
        img = _read_rgb(pr.output_path)
        anns = [a.copy() for a in pr.annotations]
    else:
        img = _read_rgb(rec.image_path)
        anns = [a.copy() for a in dataset.effective_annotations(rec)]

    out_img, out_anns = _apply_albumentations_once(img, anns, cfg)
    applied = [k for k, v in cfg.methods.items() if v.enabled]

    h, w = out_img.shape[:2]
    partners = [p for p in pool if p.image_path and not p.unreadable]
    for adv_name, fn in (("mixup", _apply_mixup), ("cutmix", _apply_cutmix), ("copy_paste", _apply_copy_paste)):
        sel = cfg.methods.get(adv_name)
        if sel and sel.enabled and partners and rng.random() < sel.probability:
            p_rec = rng.choice(partners)
            p_img = _read_rgb(dataset.processed[p_rec.key].output_path if p_rec.key in dataset.processed else p_rec.image_path)
            p_anns = dataset.processed[p_rec.key].annotations if p_rec.key in dataset.processed else dataset.effective_annotations(p_rec)
            out_img, out_anns = fn(out_img, out_anns, p_img, [a.copy() for a in p_anns], rng)

    mos = cfg.methods.get("mosaic")
    if mos and mos.enabled and len(partners) >= 3 and rng.random() < mos.probability:
        chosen = [rng.choice(partners) for _ in range(3)]
        items = [(out_img, out_anns)]
        for cr in chosen:
            ci = _read_rgb(dataset.processed[cr.key].output_path if cr.key in dataset.processed else cr.image_path)
            ca = dataset.processed[cr.key].annotations if cr.key in dataset.processed else dataset.effective_annotations(cr)
            items.append((ci, [a.copy() for a in ca]))
        out_img, out_anns = _apply_mosaic(items, h, w)

    return out_img, out_anns, applied


def draw_annotations_overlay(rgb: np.ndarray, anns: Sequence[Annotation], names: Sequence[str]) -> np.ndarray:
    """Render YOLO bboxes & polygons onto an RGB image copy for visual inspection."""
    vis = rgb.copy()
    h, w = vis.shape[:2]
    for a in anns:
        if not a.finite:
            continue
        hue = int(((a.class_id if a.class_id >= 0 else 0) * 47) % 180)
        col = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[hue, 220, 240]]]), cv2.COLOR_HSV2RGB)[0, 0])
        label = names[a.class_id] if 0 <= a.class_id < len(names) else str(a.class_id)
        if a.kind == "bbox" and len(a.coords) == 4:
            x0, y0, x1, y1 = a.bbox_xyxy()
            p0 = (int(round(x0 * w)), int(round(y0 * h)))
            p1 = (int(round(x1 * w)), int(round(y1 * h)))
            cv2.rectangle(vis, p0, p1, col, 2)
            cv2.putText(vis, label, (p0[0], max(12, p0[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        elif a.kind == "polygon" and len(a.coords) >= 6:
            pts = np.array(a.points(), dtype=np.float32)
            pts[:, 0] *= w
            pts[:, 1] *= h
            ipts = np.round(pts).astype(np.int32)
            cv2.polylines(vis, [ipts], True, col, 2)
            cv2.putText(vis, label, (int(ipts[0, 0]), max(12, int(ipts[0, 1]) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return vis


def run_augmentation_batch(dataset: Dataset, cfg: AugmentationConfig,
                           progress: Optional[ProgressFn] = None,
                           cancel: Optional[CancelFlag] = None) -> dict:
    """Generate augmented images into workspace/augmented/ (train split only by default)."""
    cancel = cancel or CancelFlag()
    progress = progress or (lambda *_: None)
    dirs = workspace_subdirs(dataset)
    aug_dir = dirs["augmented"]
    rng = random.Random(cfg.seed)

    targets = [
        r for r in dataset.records
        if r.image_path and not r.unreadable and (not cfg.train_only or r.split in ("train", "all"))
    ]
    dataset.augmented = []
    copies = max(1, int(cfg.copies_per_image))
    total_jobs = len(targets) * copies
    done = 0
    failed: List[str] = []

    for rec in targets:
        for c_idx in range(1, copies + 1):
            cancel.check()
            if done % 5 == 0:
                progress(done, total_jobs, f"Augmenting {rec.name} ({done}/{total_jobs})")
            try:
                out_img, out_anns, applied = augment_sample(rec, dataset, cfg, targets, rng)
                sub = aug_dir / rec.split
                sub.mkdir(parents=True, exist_ok=True)
                out_path = sub / f"{rec.stem}_aug{c_idx}.png"
                Image.fromarray(out_img).save(out_path)
                h, w = out_img.shape[:2]
                dataset.augmented.append(AugmentedRecord(
                    source_key=rec.key, split=rec.split, image_path=out_path,
                    width=w, height=h, annotations=out_anns, applied_ops=applied,
                ))
            except Exception as e:  # noqa: BLE001
                failed.append(f"{rec.name} (copy {c_idx}): {e}")
            done += 1

    dataset.augmentation_config = cfg.to_dict()
    progress(total_jobs, total_jobs, f"Generated {len(dataset.augmented)} augmented images")
    return {"generated": len(dataset.augmented), "total_requested": total_jobs, "failed": failed}

