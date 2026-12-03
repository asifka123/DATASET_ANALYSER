"""Application settings persisted as a small JSON file."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

APP_NAME = "EMBSYS DATASET ANALYSER"
APP_VERSION = "1.0.0"


def app_data_dir() -> Path:
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    p = Path(base) / "DatasetQualityChecker"
    p.mkdir(parents=True, exist_ok=True)
    return p


DUPLICATE_THRESHOLDS = {"Strict": 2, "Balanced": 5, "Sensitive": 10}   # pHash hamming distance


@dataclass
class Settings:
    default_dataset_dir: str = ""
    default_export_dir: str = ""
    annotation_format: str = "auto"          # auto | detection | segmentation
    empty_label_severity: str = "warning"    # allowed | warning | error
    missing_label_severity: str = "error"    # warning | error
    duplicate_threshold: str = "Balanced"    # Strict | Balanced | Sensitive
    detect_exact_duplicates: bool = True
    detect_near_duplicates: bool = False
    min_bbox_px: float = 4.0                 # warn when bbox side < this many pixels
    min_polygon_area_px: float = 16.0        # warn when polygon area < this many px^2
    max_area_ratio: float = 0.9              # warn when object covers more than this fraction
    # image quality screening thresholds
    enable_quality_checks: bool = True
    blur_laplacian_min: float = 50.0         # Laplacian variance below -> blurry warning
    min_resolution_px: int = 64              # min(width, height) below -> low-res warning
    dark_brightness_max: float = 40.0        # mean luminance 0..255 below -> dark/underexposed
    overexposed_brightness_min: float = 220.0  # mean luminance 0..255 above -> overexposed
    low_contrast_std_max: float = 18.0       # luminance std below -> low contrast
    high_noise_max: float = 25.0             # high-pass noise std above -> excessive noise
    batch_size: int = 32
    theme: str = "dark"                      # dark | light

    @property
    def near_threshold(self) -> int:
        return DUPLICATE_THRESHOLDS.get(self.duplicate_threshold, 5)

    # ---- persistence ----
    @staticmethod
    def path() -> Path:
        return app_data_dir() / "settings.json"

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or cls.path()
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: Path | None = None) -> None:
        path = path or self.path()
        try:
            Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        except OSError:
            pass
