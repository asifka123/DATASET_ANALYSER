"""YOLO detection / segmentation label validation."""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config.settings import Settings
from models.annotation import Annotation
from models.dataset import Dataset, ImageRecord
from models.issue import Issue, IssueType as T, Severity

EPS = 1e-6
Finding = Tuple[str, Severity, str]     # (issue_type, severity, description)


def validate_annotation(ann: Annotation, fmt: str, num_classes: int, settings: Settings,
                        img_size: Optional[Tuple[int, int]] = None) -> List[Finding]:
    """Validate one parsed annotation against the dataset format (pure function)."""
    out: List[Finding] = []
    E, W = Severity.ERROR, Severity.WARNING
    n = len(ann.coords)

    if ann.kind == "invalid":
        return [(T.MALFORMED_LINE, E, f"Malformed line: {ann.parse_error}")]

    # class id
    if ann.class_error:
        out.append((T.INVALID_CLASS_ID, E, ann.class_error))
    elif ann.class_id < 0:
        out.append((T.CLASS_OUT_OF_RANGE, E, f"Class ID {ann.class_id} is negative"))
    elif num_classes > 0 and ann.class_id >= num_classes:
        out.append((T.CLASS_OUT_OF_RANGE, E,
                    f"Class ID {ann.class_id} is outside the valid range 0-{num_classes - 1}"))

    if fmt == "segmentation":
        out += _validate_polygon(ann, n, settings, img_size)
    else:
        out += _validate_bbox(ann, n, settings, img_size, fmt)
    return out


def _validate_bbox(ann: Annotation, n: int, settings: Settings,
                   img_size: Optional[Tuple[int, int]], fmt: str) -> List[Finding]:
    E, W = Severity.ERROR, Severity.WARNING
    if n != 4:
        if ann.kind == "polygon" and n >= 6:
            return [(T.FORMAT_MISMATCH, E,
                     f"Polygon with {n // 2} points found in a detection dataset "
                     "(expected: class x_center y_center width height)")]
        return [(T.MALFORMED_LINE, E,
                 f"Detection annotation must contain exactly 5 values (found {n + 1})")]
    out: List[Finding] = []
    if not ann.finite:
        return out + [(T.NON_FINITE, E, "Coordinates contain NaN or infinity")]
    xc, yc, w, h = ann.coords
    ok = True
    if not 0 <= xc <= 1:
        out.append((T.COORD_OUT_OF_RANGE, E, f"x_center {xc:.4f} is outside 0-1")); ok = False
    if not 0 <= yc <= 1:
        out.append((T.COORD_OUT_OF_RANGE, E, f"y_center {yc:.4f} is outside 0-1")); ok = False
    if w <= 0 or h <= 0:
        out.append((T.INVALID_SIZE, E, f"Width/height must be greater than zero (w={w:.4f}, h={h:.4f})"))
        ok = False
    elif w > 1 + EPS or h > 1 + EPS:
        out.append((T.INVALID_SIZE, E, f"Width/height outside normalised range (w={w:.4f}, h={h:.4f})"))
        ok = False
    if not ok:
        return out
    x0, y0, x1, y1 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
    if x0 < -EPS or y0 < -EPS or x1 > 1 + EPS or y1 > 1 + EPS:
        out.append((T.BBOX_OUTSIDE, E,
                    f"Box extends outside the image (x {x0:.4f}..{x1:.4f}, y {y0:.4f}..{y1:.4f})"))
    if img_size:
        pw, ph = w * img_size[0], h * img_size[1]
        if min(pw, ph) < settings.min_bbox_px:
            out.append((T.TINY_BBOX, W, f"Very small box: {pw:.1f}x{ph:.1f} px "
                                        f"(minimum {settings.min_bbox_px:g} px)"))
    elif min(w, h) < 0.002:
        out.append((T.TINY_BBOX, W, f"Very small box: w={w:.4f}, h={h:.4f}"))
    if w * h > settings.max_area_ratio:
        out.append((T.LARGE_BBOX, W, f"Box covers {w * h:.0%} of the image"))
    return out


def _validate_polygon(ann: Annotation, n: int, settings: Settings,
                      img_size: Optional[Tuple[int, int]]) -> List[Finding]:
    E, W = Severity.ERROR, Severity.WARNING
    out: List[Finding] = []
    if n == 0:
        return out + [(T.MISSING_COORDS, E, "Polygon has no coordinates")]
    if n % 2:
        out.append((T.ODD_COORDS, E, f"Odd number of coordinate values ({n})"))
    npts = n // 2
    if npts < 3:
        hint = " (looks like a detection line)" if n == 4 else ""
        out.append((T.FEW_POINTS, E, f"Polygon has only {npts} point(s), at least 3 required{hint}"))
    if not ann.finite:
        return out + [(T.NON_FINITE, E, "Coordinates contain NaN or infinity")]
    if out:
        return out
    bad = [c for c in ann.coords if c < 0 or c > 1]
    if bad:
        out.append((T.COORD_OUT_OF_RANGE, E,
                    f"{len(bad)} coordinate value(s) outside 0-1 (e.g. {bad[0]:.4f})"))
    if max(abs(c) for c in ann.coords) > 1e4:
        return out + [(T.NOT_RENDERABLE, E, "Coordinates are too large to render")]
    pts = np.array(ann.points(), dtype=np.float32)
    try:  # rendering check
        mask = np.zeros((64, 64), np.uint8)
        cv2.fillPoly(mask, [np.clip(pts * 64, -1e4, 1e4).astype(np.int32)], 1)
    except Exception as e:  # noqa: BLE001
        return out + [(T.NOT_RENDERABLE, E, f"Polygon cannot be rendered: {e}")]
    area = float(cv2.contourArea(pts))
    if area < 1e-12:
        out.append((T.ZERO_AREA, E, "Polygon has zero area (collinear or repeated points)"))
        return out
    if img_size:
        a_px = area * img_size[0] * img_size[1]
        if a_px < settings.min_polygon_area_px:
            out.append((T.TINY_POLYGON, W, f"Very small polygon: {a_px:.1f} px² "
                                            f"(minimum {settings.min_polygon_area_px:g} px²)"))
    elif area < 1e-5:
        out.append((T.TINY_POLYGON, W, f"Very small polygon (normalised area {area:.2e})"))
    if area > settings.max_area_ratio:
        out.append((T.LARGE_POLYGON, W, f"Polygon covers {area:.0%} of the image"))
    return out


def _mk_issue(rec: ImageRecord, ann: Optional[Annotation], f: Finding) -> Issue:
    return Issue(
        image_name=rec.name, image_path=rec.key, label_path=str(rec.label_path or ""),
        issue_type=f[0], severity=f[1], description=f[2],
        line_number=ann.line_number if ann else None,
        class_id=ann.class_id if ann and ann.class_id >= 0 else None, split=rec.split)


def validate_record(rec: ImageRecord, anns: Sequence[Annotation], dataset: Dataset,
                    settings: Settings) -> List[Issue]:
    """Validate all annotations of a record and return annotation-level issues."""
    fmt = resolve_format(dataset, settings)
    size = (rec.width, rec.height) if rec.width and rec.height else None
    issues: List[Issue] = []
    for a in anns:
        for f in validate_annotation(a, fmt, len(dataset.names), settings, size):
            issues.append(_mk_issue(rec, a, f))
    return issues


def resolve_format(dataset: Dataset, settings: Settings) -> str:
    if settings.annotation_format in ("detection", "segmentation"):
        return settings.annotation_format
    return dataset.fmt if dataset.fmt in ("detection", "segmentation") else "detection"
