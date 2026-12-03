"""Image quality screening metrics (blur, resolution, exposure, contrast, noise)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from config.settings import Settings
from models.dataset import ImageRecord
from models.issue import Issue, IssueType as T, Severity


def compute_quality_metrics(path: Path, width: int, height: int) -> Dict[str, float]:
    """Compute screening quality metrics on a memory-efficient downscaled grayscale view."""
    with Image.open(path) as im:
        im.draft("L", (512, 512))
        gray = np.array(im.convert("L"), dtype=np.uint8)
    if max(gray.shape) > 512:
        scale = 512.0 / max(gray.shape)
        gray = cv2.resize(gray, (max(1, int(gray.shape[1] * scale)), max(1, int(gray.shape[0] * scale))))

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_lum = float(gray.mean())
    std_lum = float(gray.std())
    # High-pass noise estimate: std of (gray - medianBlur(gray, 3))
    denoised = cv2.medianBlur(gray, 3)
    noise_std = float(np.std(gray.astype(np.float32) - denoised.astype(np.float32)))
    return {
        "width": float(width),
        "height": float(height),
        "laplacian_var": lap_var,
        "mean_brightness": mean_lum,
        "contrast_std": std_lum,
        "noise_std": noise_std,
    }


def inspect_image_quality(rec: ImageRecord, settings: Settings) -> Tuple[Dict[str, float], List[Issue]]:
    """Run configurable quality screening checks on one readable image record."""
    if not rec.image_path or rec.unreadable or not rec.width or not rec.height:
        return {}, []
    try:
        m = compute_quality_metrics(rec.image_path, rec.width, rec.height)
    except Exception:  # noqa: BLE001
        return {}, []

    issues: List[Issue] = []

    def mk(itype: str, desc: str) -> Issue:
        return Issue(rec.name, rec.key, str(rec.label_path or ""), itype,
                     Severity.WARNING, desc, split=rec.split)

    if min(rec.width, rec.height) < settings.min_resolution_px:
        issues.append(mk(T.LOW_RESOLUTION,
                         f"Low resolution {rec.width}x{rec.height} px (minimum {settings.min_resolution_px} px)"))
    if m["laplacian_var"] < settings.blur_laplacian_min:
        issues.append(mk(T.BLURRY_IMAGE,
                         f"Possible blur: Laplacian variance {m['laplacian_var']:.1f} < {settings.blur_laplacian_min:g}"))
    if m["mean_brightness"] < settings.dark_brightness_max:
        issues.append(mk(T.DARK_IMAGE,
                         f"Dark/underexposed: mean brightness {m['mean_brightness']:.1f} < {settings.dark_brightness_max:g}"))
    elif m["mean_brightness"] > settings.overexposed_brightness_min:
        issues.append(mk(T.OVEREXPOSED_IMAGE,
                         f"Overexposed: mean brightness {m['mean_brightness']:.1f} > {settings.overexposed_brightness_min:g}"))
    if m["contrast_std"] < settings.low_contrast_std_max:
        issues.append(mk(T.LOW_CONTRAST,
                         f"Low contrast: std {m['contrast_std']:.1f} < {settings.low_contrast_std_max:g}"))
    if m["noise_std"] > settings.high_noise_max:
        issues.append(mk(T.EXCESSIVE_NOISE,
                         f"High noise indicator: residual std {m['noise_std']:.1f} > {settings.high_noise_max:g}"))
    return m, issues

