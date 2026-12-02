"""Annotation model for YOLO detection (bbox) and segmentation (polygon) lines."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Annotation:
    class_id: int
    kind: str                       # "bbox" | "polygon" | "invalid"
    coords: List[float] = field(default_factory=list)   # bbox: xc,yc,w,h ; polygon: x1,y1,...
    line_number: int = 0
    raw: str = ""
    class_error: Optional[str] = None
    parse_error: Optional[str] = None

    # ---- geometry helpers (all normalised 0..1 unless stated) ----
    @property
    def finite(self) -> bool:
        return all(math.isfinite(c) for c in self.coords)

    def bbox_xyxy(self) -> Tuple[float, float, float, float]:
        if self.kind == "bbox":
            xc, yc, w, h = self.coords
            return xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
        pts = self.points()
        if not pts:
            return 0.0, 0.0, 0.0, 0.0
        xs, ys = zip(*pts)
        return min(xs), min(ys), max(xs), max(ys)

    def points(self) -> List[Tuple[float, float]]:
        if self.kind != "polygon" or len(self.coords) % 2:
            return []
        return [(self.coords[i], self.coords[i + 1]) for i in range(0, len(self.coords), 2)]

    @property
    def renderable(self) -> bool:
        if not self.finite:
            return False
        if self.kind == "bbox":
            return True
        return self.kind == "polygon" and len(self.coords) >= 6 and len(self.coords) % 2 == 0

    def area(self) -> float:
        """Normalised area (bbox w*h or polygon area via OpenCV)."""
        if not self.finite:
            return 0.0
        if self.kind == "bbox":
            return abs(self.coords[2] * self.coords[3])
        pts = self.points()
        if len(pts) < 3:
            return 0.0
        return float(cv2.contourArea(np.array(pts, dtype=np.float32)))

    def to_line(self) -> str:
        if self.kind == "invalid":
            return self.raw.strip()
        return f"{self.class_id} " + " ".join(f"{c:.6f}" for c in self.coords)

    def copy(self) -> "Annotation":
        return Annotation(self.class_id, self.kind, list(self.coords), self.line_number,
                          self.raw, self.class_error, self.parse_error)
