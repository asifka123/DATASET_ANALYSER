"""Image preprocessing engine with 7 categories and annotation geometry sync."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from core.pipeline_manager import PipelineOperation, ProcessingPipeline, workspace_subdirs
from models.annotation import Annotation
from models.dataset import Dataset, ImageRecord, ProcessedRecord
from utils.file_utils import CancelFlag, ProgressFn


@dataclass(frozen=True)
class ParamSpec:
    name: str
    label: str
    kind: str               # "int" | "float" | "bool" | "choice" | "str"
    default: Any
    minimum: Any = None
    maximum: Any = None
    step: Any = None
    choices: Tuple[str, ...] = ()
    odd_only: bool = False


@dataclass(frozen=True)
class OperationSpec:
    name: str
    label: str
    category: str
    params: Tuple[ParamSpec, ...] = ()
    geometric: bool = False


# ---- Parameter helpers ----
def _odd(v: int, lo: int = 3) -> int:
    v = max(lo, int(v))
    return v if v % 2 == 1 else v + 1


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


# ---- Annotation geometry transformers (normalized 0..1) ----
def _ann_to_px_poly(ann: Annotation, w: int, h: int) -> Optional[np.ndarray]:
    if not ann.finite:
        return None
    if ann.kind == "bbox" and len(ann.coords) == 4:
        xc, yc, bw, bh = ann.coords
        x0, y0 = (xc - bw / 2) * w, (yc - bh / 2) * h
        x1, y1 = (xc + bw / 2) * w, (yc + bh / 2) * h
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    if ann.kind == "polygon" and len(ann.coords) >= 6:
        pts = np.array(ann.points(), dtype=np.float32)
        pts[:, 0] *= w
        pts[:, 1] *= h
        return pts
    return None


def _px_poly_to_ann(ann: Annotation, pts: np.ndarray, new_w: int, new_h: int) -> Optional[Annotation]:
    if new_w <= 0 or new_h <= 0 or len(pts) == 0:
        return None
    xs = np.clip(pts[:, 0] / float(new_w), 0.0, 1.0)
    ys = np.clip(pts[:, 1] / float(new_h), 0.0, 1.0)
    if ann.kind == "bbox":
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        bw, bh = x1 - x0, y1 - y0
        if bw < 1e-4 or bh < 1e-4:
            return None
        out = ann.copy()
        out.coords = [(x0 + x1) / 2.0, (y0 + y1) / 2.0, bw, bh]
        return out
    if ann.kind == "polygon":
        if len(xs) < 3:
            return None
        out = ann.copy()
        flat: List[float] = []
        for x, y in zip(xs, ys):
            flat.extend([float(x), float(y)])
        out.coords = flat
        return out
    return ann.copy()


def _transform_anns_matrix(anns: Sequence[Annotation], mat: np.ndarray,
                           old_w: int, old_h: int, new_w: int, new_h: int,
                           perspective: bool = False) -> List[Annotation]:
    out: List[Annotation] = []
    for a in anns:
        pts = _ann_to_px_poly(a, old_w, old_h)
        if pts is None:
            continue
        src = pts.reshape(1, -1, 2)
        dst = cv2.perspectiveTransform(src, mat) if perspective else cv2.transform(src, mat)
        res = _px_poly_to_ann(a, dst.reshape(-1, 2), new_w, new_h)
        if res is not None:
            out.append(res)
    return out


def _transform_anns_crop(anns: Sequence[Annotation], x0: int, y0: int, cw: int, ch: int,
                         old_w: int, old_h: int) -> List[Annotation]:
    mat = np.array([[1.0, 0.0, float(-x0)], [0.0, 1.0, float(-y0)]], dtype=np.float32)
    return _transform_anns_matrix(anns, mat, old_w, old_h, cw, ch)


def _transform_anns_letterbox(anns: Sequence[Annotation], scale: float, pad_x: int, pad_y: int,
                              old_w: int, old_h: int, new_w: int, new_h: int) -> List[Annotation]:
    mat = np.array([[scale, 0.0, float(pad_x)], [0.0, scale, float(pad_y)]], dtype=np.float32)
    return _transform_anns_matrix(anns, mat, old_w, old_h, new_w, new_h)


# ---- Individual operations (RGB uint8 in -> RGB uint8 out + updated annotations) ----
def _op_resize(img: np.ndarray, anns: List[Annotation], p: dict) -> Tuple[np.ndarray, List[Annotation]]:
    h, w = img.shape[:2]
    preset = p.get("preset", "Custom")
    if preset != "Custom" and "x" in str(preset):
        tw, th = [int(x) for x in str(preset).split("x")]
    else:
        tw, th = max(8, int(p.get("width", 640))), max(8, int(p.get("height", 640)))
    keep_ar = bool(p.get("maintain_aspect_ratio", True))
    letterbox = bool(p.get("letterbox", True))
    pad_val = int(p.get("pad_value", 114))
    if keep_ar:
        sc = min(tw / w, th / h)
        nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if letterbox:
            canvas = np.full((th, tw, 3), pad_val, dtype=np.uint8)
            px, py = (tw - nw) // 2, (th - nh) // 2
            canvas[py:py + nh, px:px + nw] = resized
            new_anns = _transform_anns_letterbox(anns, sc, px, py, w, h, tw, th)
            return canvas, new_anns
        return resized, [a.copy() for a in anns]
    resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_LINEAR)
    return resized, [a.copy() for a in anns]


def _op_normalize(img: np.ndarray, anns: List[Annotation], p: dict) -> Tuple[np.ndarray, List[Annotation]]:
    # For uint8 preview/disk storage we map normalized range back to viewable 0..255;
    # exact normalization mode is stored in pipeline_config for training/export.
    mode = p.get("mode", "0_1")
    arr = img.astype(np.float32) / 255.0
    if mode == "-1_1":
        norm = arr * 2.0 - 1.0
        vis = np.clip((norm + 1.0) * 127.5, 0, 255).astype(np.uint8)
    elif mode == "mean_std":
        try:
            mean = np.array([float(x) for x in str(p.get("mean", "0.485,0.456,0.406")).split(",")[:3]], np.float32)
            std = np.array([float(x) for x in str(p.get("std", "0.229,0.224,0.225")).split(",")[:3]], np.float32)
            std = np.where(std == 0, 1.0, std)
            norm = (arr - mean) / std
            lo, hi = norm.min(), norm.max()
            vis = np.clip((norm - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
        except Exception:  # noqa: BLE001
            vis = img.copy()
    else:
        vis = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return vis, [a.copy() for a in anns]


def _op_grayscale(img: np.ndarray, anns: List[Annotation], _p: dict) -> Tuple[np.ndarray, List[Annotation]]:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB), [a.copy() for a in anns]


def _op_rgb(img: np.ndarray, anns: List[Annotation], _p: dict) -> Tuple[np.ndarray, List[Annotation]]:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), [a.copy() for a in anns]
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2RGB), [a.copy() for a in anns]
    return img.copy(), [a.copy() for a in anns]


def _op_format_convert(img: np.ndarray, anns: List[Annotation], _p: dict) -> Tuple[np.ndarray, List[Annotation]]:
    return img.copy(), [a.copy() for a in anns]


def _op_crop(img: np.ndarray, anns: List[Annotation], p: dict) -> Tuple[np.ndarray, List[Annotation]]:
    h, w = img.shape[:2]
    x0 = int(np.clip(float(p.get("x", 0.0)), 0.0, 0.95) * w)
    y0 = int(np.clip(float(p.get("y", 0.0)), 0.0, 0.95) * h)
    cw = max(8, int(np.clip(float(p.get("width", 1.0)), 0.05, 1.0) * w))
    ch = max(8, int(np.clip(float(p.get("height", 1.0)), 0.05, 1.0) * h))
    x1, y1 = min(w, x0 + cw), min(h, y0 + ch)
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    return img[y0:y1, x0:x1].copy(), _transform_anns_crop(anns, x0, y0, cw, ch, w, h)


def _op_aspect_ratio(img: np.ndarray, anns: List[Annotation], p: dict) -> Tuple[np.ndarray, List[Annotation]]:
    h, w = img.shape[:2]
    ratio_str = p.get("target_ratio", "1:1")
    ratios = {"1:1": 1.0, "4:3": 4 / 3, "16:9": 16 / 9, "3:2": 1.5}
    tr = ratios.get(ratio_str, float(p.get("custom_ratio", 1.0)))
    tr = max(0.2, min(5.0, tr))
    mode = p.get("mode", "pad")
    cur = w / h
    if abs(cur - tr) < 1e-3:
        return img.copy(), [a.copy() for a in anns]
    if mode == "crop":
        if cur > tr:
            nw, nh = max(8, int(round(h * tr))), h
            x0, y0 = (w - nw) // 2, 0
        else:
            nw, nh = w, max(8, int(round(w / tr)))
            x0, y0 = 0, (h - nh) // 2
        return img[y0:y0 + nh, x0:x0 + nw].copy(), _transform_anns_crop(anns, x0, y0, nw, nh, w, h)
    # pad
    if cur > tr:
        tw, th = w, max(h, int(round(w / tr)))
    else:
        tw, th = max(w, int(round(h * tr))), h
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    px, py = (tw - w) // 2, (th - h) // 2
    canvas[py:py + h, px:px + w] = img
    return canvas, _transform_anns_letterbox(anns, 1.0, px, py, w, h, tw, th)


# ---- B. Filtering ----
def _op_gaussian_blur(img, anns, p):
    k = _odd(int(p.get("kernel_size", 5)), 1)
    sx = float(p.get("sigma_x", 0.0))
    sy = float(p.get("sigma_y", 0.0))
    return cv2.GaussianBlur(img, (k, k), sigmaX=sx, sigmaY=sy), [a.copy() for a in anns]


def _op_median_blur(img, anns, p):
    k = _odd(int(p.get("kernel_size", 5)), 3)
    return cv2.medianBlur(img, k), [a.copy() for a in anns]


def _op_bilateral(img, anns, p):
    d = max(1, int(p.get("diameter", 9)))
    sc = float(p.get("sigma_color", 75.0))
    ss = float(p.get("sigma_space", 75.0))
    return cv2.bilateralFilter(img, d, sc, ss), [a.copy() for a in anns]


def _op_box_filter(img, anns, p):
    k = max(1, int(p.get("kernel_size", 5)))
    return cv2.blur(img, (k, k)), [a.copy() for a in anns]


def _op_nlm_denoising(img, anns, p):
    h_val = float(p.get("h", 10.0))
    tw = _odd(int(p.get("template_window", 7)), 3)
    sw = _odd(int(p.get("search_window", 21)), 7)
    return cv2.fastNlMeansDenoisingColored(img, None, h_val, h_val, tw, sw), [a.copy() for a in anns]


def _op_motion_blur(img, anns, p):
    k = _odd(int(p.get("kernel_size", 9)), 3)
    angle = float(p.get("angle", 0.0))
    ker = np.zeros((k, k), dtype=np.float32)
    ker[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle, 1.0)
    ker = cv2.warpAffine(ker, rot, (k, k))
    s = ker.sum()
    if s > 0:
        ker /= s
    return cv2.filter2D(img, -1, ker), [a.copy() for a in anns]


def _op_sharpen(img, anns, p):
    strength = float(p.get("strength", 1.0))
    blur = cv2.GaussianBlur(img, (0, 0), 1.5)
    out = cv2.addWeighted(img, 1.0 + strength, blur, -strength, 0)
    return np.clip(out, 0, 255).astype(np.uint8), [a.copy() for a in anns]


def _op_laplacian(img, anns, p):
    k = _odd(int(p.get("kernel_size", 3)), 1)
    blend = float(p.get("blend", 0.5))
    lap = cv2.Laplacian(img, cv2.CV_16S, ksize=k)
    lap_u8 = cv2.convertScaleAbs(lap)
    out = cv2.addWeighted(img, 1.0 - blend, lap_u8, blend, 0)
    return out, [a.copy() for a in anns]


def _op_high_pass(img, anns, p):
    k = _odd(int(p.get("kernel_size", 11)), 3)
    low = cv2.GaussianBlur(img, (k, k), 0)
    hp = cv2.subtract(img, low) + 127
    return np.clip(hp, 0, 255).astype(np.uint8), [a.copy() for a in anns]


# ---- C. Enhancement ----
def _op_hist_eq(img, anns, _p):
    ycrcb = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB), [a.copy() for a in anns]


def _op_clahe(img, anns, p):
    clip = float(p.get("clip_limit", 2.0))
    grid = max(2, int(p.get("tile_grid_size", 8)))
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), [a.copy() for a in anns]


def _op_contrast_stretch(img, anns, p):
    lo_p = float(p.get("low_pct", 2.0))
    hi_p = float(p.get("high_pct", 98.0))
    out = img.astype(np.float32)
    for c in range(3):
        lo, hi = np.percentile(out[:, :, c], [lo_p, hi_p])
        if hi > lo:
            out[:, :, c] = np.clip((out[:, :, c] - lo) * 255.0 / (hi - lo), 0, 255)
    return out.astype(np.uint8), [a.copy() for a in anns]


def _op_gamma(img, anns, p):
    g = max(0.05, float(p.get("gamma", 1.2)))
    inv = 1.0 / g
    table = np.array([((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, table), [a.copy() for a in anns]


def _op_brightness(img, anns, p):
    delta = float(p.get("delta", 20.0))
    return np.clip(img.astype(np.float32) + delta, 0, 255).astype(np.uint8), [a.copy() for a in anns]


def _op_contrast(img, anns, p):
    alpha = float(p.get("alpha", 1.2))
    out = (img.astype(np.float32) - 127.5) * alpha + 127.5
    return np.clip(out, 0, 255).astype(np.uint8), [a.copy() for a in anns]


def _op_unsharp_mask(img, anns, p):
    rad = max(1.0, float(p.get("radius", 2.0)))
    amt = float(p.get("amount", 1.5))
    blur = cv2.GaussianBlur(img, (0, 0), rad)
    out = cv2.addWeighted(img, 1.0 + amt, blur, -amt, 0)
    return np.clip(out, 0, 255).astype(np.uint8), [a.copy() for a in anns]


# ---- D. Color Processing ----
def _op_color_space(space: str):
    def fn(img, anns, _p):
        if space == "HSV":
            return cv2.cvtColor(img, cv2.COLOR_RGB2HSV), [a.copy() for a in anns]
        if space == "LAB":
            return cv2.cvtColor(img, cv2.COLOR_RGB2LAB), [a.copy() for a in anns]
        if space == "YCrCb":
            return cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb), [a.copy() for a in anns]
        return img.copy(), [a.copy() for a in anns]
    return fn


def _op_white_balance(img, anns, p):
    strength = float(p.get("strength", 1.0))
    arr = img.astype(np.float32)
    avg = arr.mean(axis=(0, 1))
    gray = float(avg.mean())
    gains = np.where(avg > 1e-3, gray / avg, 1.0)
    balanced = np.clip(arr * gains, 0, 255)
    out = arr * (1.0 - strength) + balanced * strength
    return np.clip(out, 0, 255).astype(np.uint8), [a.copy() for a in anns]


def _op_color_correction(img, anns, p):
    gains = np.array([float(p.get("r_gain", 1.0)), float(p.get("g_gain", 1.0)),
                      float(p.get("b_gain", 1.0))], dtype=np.float32)
    return np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8), [a.copy() for a in anns]


def _op_saturation(img, anns, p):
    scale = float(p.get("scale", 1.2))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * scale, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB), [a.copy() for a in anns]


def _op_hue(img, anns, p):
    shift = float(p.get("shift", 15.0)) / 2.0  # OpenCV hue is 0..179
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + shift) % 180.0
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB), [a.copy() for a in anns]


def _op_channel_extract(img, anns, p):
    sp = p.get("space", "RGB")
    ch = max(0, min(2, int(p.get("channel", 0))))
    colored = bool(p.get("colored", False))
    conv = {"HSV": cv2.COLOR_RGB2HSV, "LAB": cv2.COLOR_RGB2LAB, "YCrCb": cv2.COLOR_RGB2YCrCb}.get(sp)
    src = cv2.cvtColor(img, conv) if conv else img
    plane = src[:, :, ch]
    if colored and sp == "RGB":
        out = np.zeros_like(img)
        out[:, :, ch] = plane
        return out, [a.copy() for a in anns]
    return cv2.cvtColor(plane, cv2.COLOR_GRAY2RGB), [a.copy() for a in anns]


# ---- E. Geometric Transformations (with annotation sync) ----
def _rotate_with_anns(img: np.ndarray, anns: List[Annotation], angle: float,
                      expand: bool = False) -> Tuple[np.ndarray, List[Annotation]]:
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    nw, nh = w, h
    if expand:
        cos, sin = abs(mat[0, 0]), abs(mat[0, 1])
        nw = int(math.ceil(h * sin + w * cos))
        nh = int(math.ceil(h * cos + w * sin))
        mat[0, 2] += (nw / 2.0) - cx
        mat[1, 2] += (nh / 2.0) - cy
    out = cv2.warpAffine(img, mat, (nw, nh), borderValue=(114, 114, 114))
    return out, _transform_anns_matrix(anns, mat, w, h, nw, nh)


def _op_rotate(img, anns, p):
    return _rotate_with_anns(img, anns, float(p.get("angle", 15.0)), bool(p.get("expand", False)))


def _op_random_rotate(img, anns, p):
    max_a = float(p.get("max_angle", 25.0))
    rng = random.Random(int(p.get("seed", 42)))
    return _rotate_with_anns(img, anns, rng.uniform(-max_a, max_a), False)


def _op_flip_h(img, anns, _p):
    h, w = img.shape[:2]
    out = cv2.flip(img, 1)
    mat = np.array([[-1.0, 0.0, float(w)], [0.0, 1.0, 0.0]], dtype=np.float32)
    return out, _transform_anns_matrix(anns, mat, w, h, w, h)


def _op_flip_v(img, anns, _p):
    h, w = img.shape[:2]
    out = cv2.flip(img, 0)
    mat = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, float(h)]], dtype=np.float32)
    return out, _transform_anns_matrix(anns, mat, w, h, w, h)


def _op_translate(img, anns, p):
    h, w = img.shape[:2]
    dx = float(p.get("tx", 0.1)) * w
    dy = float(p.get("ty", 0.1)) * h
    mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    out = cv2.warpAffine(img, mat, (w, h), borderValue=(114, 114, 114))
    return out, _transform_anns_matrix(anns, mat, w, h, w, h)


def _op_scale(img, anns, p):
    h, w = img.shape[:2]
    sx = max(0.1, float(p.get("scale_x", 1.2)))
    sy = max(0.1, float(p.get("scale_y", 1.2)))
    nw, nh = max(8, int(round(w * sx))), max(8, int(round(h * sy)))
    out = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, [a.copy() for a in anns]


def _op_affine(img, anns, p):
    h, w = img.shape[:2]
    ang = math.radians(float(p.get("rotate", 10.0)))
    sc = float(p.get("scale", 1.0))
    sh = math.radians(float(p.get("shear", 5.0)))
    dx = float(p.get("tx", 0.0)) * w
    dy = float(p.get("ty", 0.0)) * h
    cx, cy = w / 2.0, h / 2.0
    m = np.array([
        [sc * math.cos(ang), -sc * math.sin(ang + sh), 0.0],
        [sc * math.sin(ang), sc * math.cos(ang + sh), 0.0],
    ], dtype=np.float32)
    m[0, 2] = cx - (m[0, 0] * cx + m[0, 1] * cy) + dx
    m[1, 2] = cy - (m[1, 0] * cx + m[1, 1] * cy) + dy
    out = cv2.warpAffine(img, m, (w, h), borderValue=(114, 114, 114))
    return out, _transform_anns_matrix(anns, m, w, h, w, h)


def _op_perspective(img, anns, p):
    h, w = img.shape[:2]
    inset = float(p.get("inset", 0.08))
    mode = p.get("mode", "top_tilt")
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    if mode == "auto_rect":
        # subtle de-keystone inverse of top_tilt
        dst = np.array([[0, 0], [w, 0], [w * (1 - inset), h], [w * inset, h]], dtype=np.float32)
    else:
        dst = np.array([[w * inset, h * inset], [w * (1 - inset), h * inset],
                        [w, h], [0, h]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, mat, (w, h), borderValue=(114, 114, 114))
    return out, _transform_anns_matrix(anns, mat, w, h, w, h, perspective=True)


def _op_random_crop(img, anns, p):
    h, w = img.shape[:2]
    r = max(0.2, min(1.0, float(p.get("crop_ratio", 0.8))))
    cw, ch = max(8, int(round(w * r))), max(8, int(round(h * r)))
    rng = random.Random(int(p.get("seed", 42)))
    x0 = rng.randint(0, max(0, w - cw))
    y0 = rng.randint(0, max(0, h - ch))
    return img[y0:y0 + ch, x0:x0 + cw].copy(), _transform_anns_crop(anns, x0, y0, cw, ch, w, h)


def _op_center_crop(img, anns, p):
    h, w = img.shape[:2]
    r = max(0.2, min(1.0, float(p.get("crop_ratio", 0.8))))
    cw, ch = max(8, int(round(w * r))), max(8, int(round(h * r)))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return img[y0:y0 + ch, x0:x0 + cw].copy(), _transform_anns_crop(anns, x0, y0, cw, ch, w, h)


# ---- F. Thresholding ----
def _op_thresh_binary(img, anns, p):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, th = cv2.threshold(g, int(p.get("thresh", 127)), int(p.get("max_val", 255)), cv2.THRESH_BINARY)
    return cv2.cvtColor(th, cv2.COLOR_GRAY2RGB), [a.copy() for a in anns]


def _op_thresh_binary_inv(img, anns, p):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, th = cv2.threshold(g, int(p.get("thresh", 127)), int(p.get("max_val", 255)), cv2.THRESH_BINARY_INV)
    return cv2.cvtColor(th, cv2.COLOR_GRAY2RGB), [a.copy() for a in anns]


def _op_thresh_adaptive_mean(img, anns, p):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    bs = _odd(int(p.get("block_size", 11)), 3)
    c = int(p.get("c", 2))
    th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, bs, c)
    return cv2.cvtColor(th, cv2.COLOR_GRAY2RGB), [a.copy() for a in anns]


def _op_thresh_otsu(img, anns, p):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    flag = cv2.THRESH_BINARY_INV if p.get("invert", False) else cv2.THRESH_BINARY
    _, th = cv2.threshold(g, 0, 255, flag | cv2.THRESH_OTSU)
    return cv2.cvtColor(th, cv2.COLOR_GRAY2RGB), [a.copy() for a in anns]


def _op_thresh_adaptive_gaussian(img, anns, p):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    bs = _odd(int(p.get("block_size", 11)), 3)
    c = int(p.get("c", 2))
    th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, c)
    return cv2.cvtColor(th, cv2.COLOR_GRAY2RGB), [a.copy() for a in anns]


# ---- G. Morphological Operations ----
_MORPH_SHAPES = {
    "rect": cv2.MORPH_RECT,
    "ellipse": cv2.MORPH_ELLIPSE,
    "cross": cv2.MORPH_CROSS,
}


def _morph(op_code: int):
    def fn(img, anns, p):
        shape = _MORPH_SHAPES.get(p.get("shape", "rect"), cv2.MORPH_RECT)
        k = _odd(int(p.get("kernel_size", 5)), 3)
        it = max(1, int(p.get("iterations", 1)))
        ker = cv2.getStructuringElement(shape, (k, k))
        if op_code in (cv2.MORPH_ERODE, cv2.MORPH_DILATE):
            out = cv2.erode(img, ker, iterations=it) if op_code == cv2.MORPH_ERODE else cv2.dilate(img, ker, iterations=it)
        else:
            out = cv2.morphologyEx(img, op_code, ker, iterations=it)
        return out, [a.copy() for a in anns]
    return fn


# ---- Registry & Catalog ----
_MORPH_PARAMS = (
    ParamSpec("shape", "Kernel shape", "choice", "rect", choices=("rect", "ellipse", "cross")),
    ParamSpec("kernel_size", "Kernel size", "int", 5, 3, 31, 2, odd_only=True),
    ParamSpec("iterations", "Iterations", "int", 1, 1, 10, 1),
)

OPERATION_SPECS: List[OperationSpec] = [
    # A. Basic
    OperationSpec("resize", "Resize", "Basic Image Processing", (
        ParamSpec("preset", "Preset", "choice", "640x640", choices=("Custom", "224x224", "320x320", "512x512", "640x640", "1024x1024")),
        ParamSpec("width", "Width", "int", 640, 8, 4096, 16),
        ParamSpec("height", "Height", "int", 640, 8, 4096, 16),
        ParamSpec("maintain_aspect_ratio", "Keep aspect ratio", "bool", True),
        ParamSpec("letterbox", "Letterbox padding", "bool", True),
        ParamSpec("pad_value", "Pad value", "int", 114, 0, 255, 1),
    ), geometric=True),
    OperationSpec("normalize", "Normalize", "Basic Image Processing", (
        ParamSpec("mode", "Mode", "choice", "0_1", choices=("0_1", "-1_1", "mean_std")),
        ParamSpec("mean", "Mean (R,G,B)", "str", "0.485,0.456,0.406"),
        ParamSpec("std", "Std (R,G,B)", "str", "0.229,0.224,0.225"),
    )),
    OperationSpec("to_grayscale", "Grayscale Conversion", "Basic Image Processing"),
    OperationSpec("to_rgb", "RGB Conversion", "Basic Image Processing"),
    OperationSpec("format_convert", "Format Conversion", "Basic Image Processing", (
        ParamSpec("format", "Output format", "choice", "png", choices=("png", "jpg", "webp", "bmp", "tiff")),
        ParamSpec("quality", "Quality (JPG/WebP)", "int", 95, 10, 100, 5),
    )),
    OperationSpec("crop", "Crop (Normalized)", "Basic Image Processing", (
        ParamSpec("x", "X start", "float", 0.1, 0.0, 0.9, 0.05),
        ParamSpec("y", "Y start", "float", 0.1, 0.0, 0.9, 0.05),
        ParamSpec("width", "Width", "float", 0.8, 0.05, 1.0, 0.05),
        ParamSpec("height", "Height", "float", 0.8, 0.05, 1.0, 0.05),
    ), geometric=True),
    OperationSpec("aspect_ratio", "Aspect Ratio Adjust", "Basic Image Processing", (
        ParamSpec("target_ratio", "Target ratio", "choice", "1:1", choices=("1:1", "4:3", "16:9", "3:2", "Custom")),
        ParamSpec("custom_ratio", "Custom W/H", "float", 1.0, 0.2, 5.0, 0.1),
        ParamSpec("mode", "Mode", "choice", "pad", choices=("pad", "crop")),
    ), geometric=True),

    # B. Filtering
    OperationSpec("gaussian_blur", "Gaussian Blur", "Image Filtering", (
        ParamSpec("kernel_size", "Kernel size", "int", 5, 1, 31, 2, odd_only=True),
        ParamSpec("sigma_x", "Sigma X", "float", 0.0, 0.0, 10.0, 0.5),
        ParamSpec("sigma_y", "Sigma Y", "float", 0.0, 0.0, 10.0, 0.5),
    )),
    OperationSpec("median_blur", "Median Blur", "Image Filtering", (
        ParamSpec("kernel_size", "Kernel size", "int", 5, 3, 31, 2, odd_only=True),
    )),
    OperationSpec("bilateral_filter", "Bilateral Filter", "Image Filtering", (
        ParamSpec("diameter", "Diameter", "int", 9, 1, 25, 2),
        ParamSpec("sigma_color", "Sigma Color", "float", 75.0, 1.0, 200.0, 5.0),
        ParamSpec("sigma_space", "Sigma Space", "float", 75.0, 1.0, 200.0, 5.0),
    )),
    OperationSpec("box_filter", "Box Filter", "Image Filtering", (
        ParamSpec("kernel_size", "Kernel size", "int", 5, 1, 31, 1),
    )),
    OperationSpec("nlm_denoising", "Non-Local Means Denoising", "Image Filtering", (
        ParamSpec("h", "Strength (h)", "float", 10.0, 1.0, 30.0, 1.0),
        ParamSpec("template_window", "Template window", "int", 7, 3, 15, 2, odd_only=True),
        ParamSpec("search_window", "Search window", "int", 21, 7, 35, 2, odd_only=True),
    )),
    OperationSpec("motion_blur", "Motion Blur", "Image Filtering", (
        ParamSpec("kernel_size", "Kernel size", "int", 9, 3, 31, 2, odd_only=True),
        ParamSpec("angle", "Angle (deg)", "float", 0.0, 0.0, 360.0, 15.0),
    )),
    OperationSpec("sharpen", "Sharpening Filter", "Image Filtering", (
        ParamSpec("strength", "Strength", "float", 1.0, 0.1, 5.0, 0.2),
    )),
    OperationSpec("laplacian", "Laplacian Filter", "Image Filtering", (
        ParamSpec("kernel_size", "Kernel size", "int", 3, 1, 7, 2, odd_only=True),
        ParamSpec("blend", "Blend", "float", 0.5, 0.0, 1.0, 0.1),
    )),
    OperationSpec("high_pass", "High-Pass Filter", "Image Filtering", (
        ParamSpec("kernel_size", "Kernel size", "int", 11, 3, 31, 2, odd_only=True),
    )),

    # C. Enhancement
    OperationSpec("hist_eq", "Histogram Equalization", "Image Enhancement"),
    OperationSpec("clahe", "CLAHE", "Image Enhancement", (
        ParamSpec("clip_limit", "Clip Limit", "float", 2.0, 0.5, 20.0, 0.5),
        ParamSpec("tile_grid_size", "Tile Grid Size", "int", 8, 2, 32, 2),
    )),
    OperationSpec("contrast_stretch", "Contrast Stretching", "Image Enhancement", (
        ParamSpec("low_pct", "Low percentile", "float", 2.0, 0.0, 20.0, 0.5),
        ParamSpec("high_pct", "High percentile", "float", 98.0, 80.0, 100.0, 0.5),
    )),
    OperationSpec("gamma", "Gamma Correction", "Image Enhancement", (
        ParamSpec("gamma", "Gamma", "float", 1.2, 0.1, 5.0, 0.1),
    )),
    OperationSpec("brightness", "Brightness Adjustment", "Image Enhancement", (
        ParamSpec("delta", "Brightness", "float", 20.0, -100.0, 100.0, 5.0),
    )),
    OperationSpec("contrast", "Contrast Adjustment", "Image Enhancement", (
        ParamSpec("alpha", "Contrast", "float", 1.2, 0.2, 3.0, 0.1),
    )),
    OperationSpec("enhance_sharpen", "Image Sharpening", "Image Enhancement", (
        ParamSpec("strength", "Amount", "float", 1.0, 0.1, 3.0, 0.2),
    )),
    OperationSpec("unsharp_mask", "Unsharp Masking", "Image Enhancement", (
        ParamSpec("radius", "Radius", "float", 2.0, 1.0, 15.0, 0.5),
        ParamSpec("amount", "Amount", "float", 1.5, 0.1, 3.0, 0.2),
    )),

    # D. Color Processing
    OperationSpec("color_gray", "RGB to Grayscale", "Color Processing"),
    OperationSpec("color_hsv", "RGB to HSV", "Color Processing"),
    OperationSpec("color_lab", "RGB to LAB", "Color Processing"),
    OperationSpec("color_ycrcb", "RGB to YCrCb", "Color Processing"),
    OperationSpec("white_balance", "White Balancing", "Color Processing", (
        ParamSpec("strength", "Strength", "float", 1.0, 0.0, 1.0, 0.1),
    )),
    OperationSpec("color_correction", "Color Correction", "Color Processing", (
        ParamSpec("r_gain", "Red gain", "float", 1.0, 0.2, 2.0, 0.05),
        ParamSpec("g_gain", "Green gain", "float", 1.0, 0.2, 2.0, 0.05),
        ParamSpec("b_gain", "Blue gain", "float", 1.0, 0.2, 2.0, 0.05),
    )),
    OperationSpec("saturation", "Saturation Adjustment", "Color Processing", (
        ParamSpec("scale", "Scale", "float", 1.2, 0.0, 3.0, 0.1),
    )),
    OperationSpec("hue", "Hue Adjustment", "Color Processing", (
        ParamSpec("shift", "Hue shift (deg)", "float", 15.0, -180.0, 180.0, 5.0),
    )),
    OperationSpec("channel_extract", "Color Channel Extraction", "Color Processing", (
        ParamSpec("space", "Color space", "choice", "RGB", choices=("RGB", "HSV", "LAB", "YCrCb")),
        ParamSpec("channel", "Channel index", "int", 0, 0, 2, 1),
        ParamSpec("colored", "Keep RGB tint", "bool", False),
    )),

    # E. Geometric
    OperationSpec("rotate", "Image Rotation", "Geometric Transformations", (
        ParamSpec("angle", "Angle (deg)", "float", 15.0, -180.0, 180.0, 5.0),
        ParamSpec("expand", "Expand canvas", "bool", False),
    ), geometric=True),
    OperationSpec("flip_h", "Horizontal Flip", "Geometric Transformations", geometric=True),
    OperationSpec("flip_v", "Vertical Flip", "Geometric Transformations", geometric=True),
    OperationSpec("random_rotate", "Random Rotation", "Geometric Transformations", (
        ParamSpec("max_angle", "Max angle", "float", 25.0, 0.0, 180.0, 5.0),
        ParamSpec("seed", "Seed", "int", 42, 0, 99999, 1),
    ), geometric=True),
    OperationSpec("translate", "Translation", "Geometric Transformations", (
        ParamSpec("tx", "Shift X", "float", 0.1, -0.5, 0.5, 0.05),
        ParamSpec("ty", "Shift Y", "float", 0.1, -0.5, 0.5, 0.05),
    ), geometric=True),
    OperationSpec("scale", "Scaling", "Geometric Transformations", (
        ParamSpec("scale_x", "Scale X", "float", 1.2, 0.2, 3.0, 0.1),
        ParamSpec("scale_y", "Scale Y", "float", 1.2, 0.2, 3.0, 0.1),
    ), geometric=True),
    OperationSpec("affine", "Affine Transformation", "Geometric Transformations", (
        ParamSpec("rotate", "Rotate (deg)", "float", 10.0, -45.0, 45.0, 2.0),
        ParamSpec("scale", "Scale", "float", 1.0, 0.5, 1.5, 0.05),
        ParamSpec("shear", "Shear (deg)", "float", 5.0, -30.0, 30.0, 2.0),
        ParamSpec("tx", "Shift X", "float", 0.0, -0.3, 0.3, 0.05),
        ParamSpec("ty", "Shift Y", "float", 0.0, -0.3, 0.3, 0.05),
    ), geometric=True),
    OperationSpec("perspective", "Perspective Transformation", "Geometric Transformations", (
        ParamSpec("mode", "Mode", "choice", "top_tilt", choices=("top_tilt", "auto_rect")),
        ParamSpec("inset", "Perspective inset", "float", 0.08, 0.0, 0.3, 0.02),
    ), geometric=True),
    OperationSpec("random_crop", "Random Cropping", "Geometric Transformations", (
        ParamSpec("crop_ratio", "Crop ratio", "float", 0.8, 0.2, 1.0, 0.05),
        ParamSpec("seed", "Seed", "int", 42, 0, 99999, 1),
    ), geometric=True),
    OperationSpec("center_crop", "Center Cropping", "Geometric Transformations", (
        ParamSpec("crop_ratio", "Crop ratio", "float", 0.8, 0.2, 1.0, 0.05),
    ), geometric=True),

    # F. Thresholding
    OperationSpec("thresh_binary", "Binary Thresholding", "Thresholding", (
        ParamSpec("thresh", "Threshold", "int", 127, 0, 255, 5),
        ParamSpec("max_val", "Max value", "int", 255, 1, 255, 5),
    )),
    OperationSpec("thresh_binary_inv", "Binary Inverse", "Thresholding", (
        ParamSpec("thresh", "Threshold", "int", 127, 0, 255, 5),
        ParamSpec("max_val", "Max value", "int", 255, 1, 255, 5),
    )),
    OperationSpec("thresh_adaptive_mean", "Adaptive Thresholding", "Thresholding", (
        ParamSpec("block_size", "Block size", "int", 11, 3, 51, 2, odd_only=True),
        ParamSpec("c", "Constant C", "int", 2, -20, 20, 1),
    )),
    OperationSpec("thresh_otsu", "Otsu Thresholding", "Thresholding", (
        ParamSpec("invert", "Invert", "bool", False),
    )),
    OperationSpec("thresh_adaptive_gaussian", "Gaussian Adaptive Thresholding", "Thresholding", (
        ParamSpec("block_size", "Block size", "int", 11, 3, 51, 2, odd_only=True),
        ParamSpec("c", "Constant C", "int", 2, -20, 20, 1),
    )),

    # G. Morphology
    OperationSpec("morph_erode", "Erosion", "Morphological Operations", _MORPH_PARAMS),
    OperationSpec("morph_dilate", "Dilation", "Morphological Operations", _MORPH_PARAMS),
    OperationSpec("morph_open", "Opening", "Morphological Operations", _MORPH_PARAMS),
    OperationSpec("morph_close", "Closing", "Morphological Operations", _MORPH_PARAMS),
    OperationSpec("morph_gradient", "Morphological Gradient", "Morphological Operations", _MORPH_PARAMS),
    OperationSpec("morph_tophat", "Top Hat", "Morphological Operations", _MORPH_PARAMS),
    OperationSpec("morph_blackhat", "Black Hat", "Morphological Operations", _MORPH_PARAMS),
]

SPEC_BY_NAME: Dict[str, OperationSpec] = {s.name: s for s in OPERATION_SPECS}

_HANDLERS: Dict[str, Callable[[np.ndarray, List[Annotation], dict], Tuple[np.ndarray, List[Annotation]]]] = {
    "resize": _op_resize,
    "normalize": _op_normalize,
    "to_grayscale": _op_grayscale,
    "to_rgb": _op_rgb,
    "format_convert": _op_format_convert,
    "crop": _op_crop,
    "aspect_ratio": _op_aspect_ratio,
    "gaussian_blur": _op_gaussian_blur,
    "median_blur": _op_median_blur,
    "bilateral_filter": _op_bilateral,
    "box_filter": _op_box_filter,
    "nlm_denoising": _op_nlm_denoising,
    "motion_blur": _op_motion_blur,
    "sharpen": _op_sharpen,
    "laplacian": _op_laplacian,
    "high_pass": _op_high_pass,
    "hist_eq": _op_hist_eq,
    "clahe": _op_clahe,
    "contrast_stretch": _op_contrast_stretch,
    "gamma": _op_gamma,
    "brightness": _op_brightness,
    "contrast": _op_contrast,
    "enhance_sharpen": _op_sharpen,
    "unsharp_mask": _op_unsharp_mask,
    "color_gray": _op_grayscale,
    "color_hsv": _op_color_space("HSV"),
    "color_lab": _op_color_space("LAB"),
    "color_ycrcb": _op_color_space("YCrCb"),
    "white_balance": _op_white_balance,
    "color_correction": _op_color_correction,
    "saturation": _op_saturation,
    "hue": _op_hue,
    "channel_extract": _op_channel_extract,
    "rotate": _op_rotate,
    "flip_h": _op_flip_h,
    "flip_v": _op_flip_v,
    "random_rotate": _op_random_rotate,
    "translate": _op_translate,
    "scale": _op_scale,
    "affine": _op_affine,
    "perspective": _op_perspective,
    "random_crop": _op_random_crop,
    "center_crop": _op_center_crop,
    "thresh_binary": _op_thresh_binary,
    "thresh_binary_inv": _op_thresh_binary_inv,
    "thresh_adaptive_mean": _op_thresh_adaptive_mean,
    "thresh_otsu": _op_thresh_otsu,
    "thresh_adaptive_gaussian": _op_thresh_adaptive_gaussian,
    "morph_erode": _morph(cv2.MORPH_ERODE),
    "morph_dilate": _morph(cv2.MORPH_DILATE),
    "morph_open": _morph(cv2.MORPH_OPEN),
    "morph_close": _morph(cv2.MORPH_CLOSE),
    "morph_gradient": _morph(cv2.MORPH_GRADIENT),
    "morph_tophat": _morph(cv2.MORPH_TOPHAT),
    "morph_blackhat": _morph(cv2.MORPH_BLACKHAT),
}


def default_parameters(op_name: str) -> Dict[str, Any]:
    spec = SPEC_BY_NAME[op_name]
    return {p.name: p.default for p in spec.params}


def apply_operation(img: np.ndarray, anns: Sequence[Annotation],
                    op: PipelineOperation) -> Tuple[np.ndarray, List[Annotation]]:
    handler = _HANDLERS.get(op.name)
    if handler is None:
        raise ValueError(f"Unknown preprocessing operation: {op.name}")
    params = default_parameters(op.name)
    params.update(op.parameters or {})
    return handler(img, [a.copy() for a in anns], params)


def apply_pipeline_to_array(img: np.ndarray, anns: Sequence[Annotation],
                            pipeline: ProcessingPipeline) -> Tuple[np.ndarray, List[Annotation]]:
    cur_img = img.copy()
    cur_anns = [a.copy() for a in anns]
    for op in pipeline.operations:
        if op.enabled:
            cur_img, cur_anns = apply_operation(cur_img, cur_anns, op)
    return cur_img, cur_anns


def preview_record(rec: ImageRecord, dataset: Dataset,
                   pipeline: ProcessingPipeline,
                   extra_op: Optional[PipelineOperation] = None) -> Tuple[np.ndarray, np.ndarray, List[Annotation]]:
    """Return (original_rgb, processed_rgb, transformed_annotations) for one record."""
    if not rec.image_path:
        raise ValueError("Record has no image file")
    orig = _read_rgb(rec.image_path)
    anns = dataset.effective_annotations(rec)
    proc, proc_anns = apply_pipeline_to_array(orig, anns, pipeline)
    if extra_op is not None and extra_op.enabled:
        proc, proc_anns = apply_operation(proc, proc_anns, extra_op)
    return orig, proc, proc_anns


def _output_format_from_pipeline(pipeline: ProcessingPipeline) -> Tuple[str, int]:
    fmt, quality = "png", 95
    for op in pipeline.operations:
        if op.enabled and op.name == "format_convert":
            fmt = str(op.parameters.get("format", "png")).lower()
            quality = int(op.parameters.get("quality", 95))
    return fmt, quality


def apply_pipeline_batch(dataset: Dataset, records: Sequence[ImageRecord],
                         pipeline: ProcessingPipeline,
                         progress: Optional[ProgressFn] = None,
                         cancel: Optional[CancelFlag] = None) -> dict:
    """Apply pipeline to selected records, saving non-destructively into workspace/processed/."""
    cancel = cancel or CancelFlag()
    progress = progress or (lambda *_: None)
    dirs = workspace_subdirs(dataset)
    proc_dir = dirs["processed"]
    fmt, quality = _output_format_from_pipeline(pipeline)
    ext = {"jpg": ".jpg", "jpeg": ".jpg", "png": ".png", "webp": ".webp",
           "bmp": ".bmp", "tiff": ".tiff"}.get(fmt, ".png")
    targets = [r for r in records if r.image_path and not r.unreadable]
    succeeded = 0
    failed: List[str] = []
    for idx, rec in enumerate(targets):
        cancel.check()
        if idx % 5 == 0:
            progress(idx, len(targets), f"Preprocessing {rec.name} ({idx}/{len(targets)})")
        try:
            orig = _read_rgb(rec.image_path)
            anns = dataset.effective_annotations(rec)
            out_img, out_anns = apply_pipeline_to_array(orig, anns, pipeline)
            sub = proc_dir / rec.split
            sub.mkdir(parents=True, exist_ok=True)
            out_path = sub / f"{rec.stem}{ext}"
            pil_img = Image.fromarray(out_img)
            save_kw = {"quality": quality} if ext in (".jpg", ".webp") else {}
            pil_img.save(out_path, **save_kw)
            h, w = out_img.shape[:2]
            dataset.processed[rec.key] = ProcessedRecord(
                source_key=rec.key, output_path=out_path, width=w, height=h, annotations=out_anns
            )
            succeeded += 1
        except Exception as e:  # noqa: BLE001
            failed.append(f"{rec.name}: {e}")
    dataset.pipeline_config = pipeline.to_dict()
    progress(len(targets), len(targets), f"Preprocessed {succeeded}/{len(targets)} images")
    return {"total": len(targets), "succeeded": succeeded, "failed": failed}

