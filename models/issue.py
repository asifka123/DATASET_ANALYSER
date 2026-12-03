"""Issue model shared by the scanner, validators, GUI and reports."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

_ids = itertools.count(1)


class Severity(str, Enum):
    ERROR = "ERROR"
    WARNING = "WARNING"
    INFO = "INFO"

    @property
    def rank(self) -> int:
        return {"ERROR": 0, "WARNING": 1, "INFO": 2}[self.value]


class IssueType:
    # file integrity
    MISSING_LABEL = "Missing label file"
    MISSING_IMAGE = "Missing image file"
    EMPTY_LABEL = "Empty label file"
    UNREADABLE_IMAGE = "Unreadable image"
    UNSUPPORTED_FORMAT = "Unsupported image format"
    DUPLICATE_FILENAME = "Duplicate filename"
    INVALID_STRUCTURE = "Invalid directory structure"
    NO_DATA_YAML = "data.yaml not found"
    NO_CLASS_NAMES = "No class names"
    UNUSED_CLASS = "Class without annotations"
    MIXED_FORMAT = "Mixed annotation formats"
    # annotation level
    MALFORMED_LINE = "Malformed annotation line"
    INVALID_CLASS_ID = "Invalid class ID"
    CLASS_OUT_OF_RANGE = "Class ID out of range"
    NON_FINITE = "Non-finite coordinate"
    COORD_OUT_OF_RANGE = "Coordinate out of range"
    INVALID_SIZE = "Invalid box size"
    BBOX_OUTSIDE = "Bounding box outside image"
    TINY_BBOX = "Very small bounding box"
    LARGE_BBOX = "Very large bounding box"
    FORMAT_MISMATCH = "Annotation format mismatch"
    MISSING_COORDS = "Missing polygon coordinates"
    ODD_COORDS = "Odd number of coordinates"
    FEW_POINTS = "Fewer than 3 polygon points"
    ZERO_AREA = "Zero-area polygon"
    TINY_POLYGON = "Very small polygon"
    LARGE_POLYGON = "Very large polygon"
    NOT_RENDERABLE = "Polygon cannot be rendered"
    DUPLICATE_IMAGE = "Duplicate image"
    # image quality screening
    BLURRY_IMAGE = "Blurry image (screening)"
    LOW_RESOLUTION = "Low-resolution image"
    DARK_IMAGE = "Dark / underexposed image"
    OVEREXPOSED_IMAGE = "Overexposed image"
    LOW_CONTRAST = "Low-contrast image"
    EXCESSIVE_NOISE = "Excessive noise"

    FILE_LEVEL = {
        MISSING_LABEL, MISSING_IMAGE, EMPTY_LABEL, UNREADABLE_IMAGE, UNSUPPORTED_FORMAT,
        DUPLICATE_FILENAME, INVALID_STRUCTURE, NO_DATA_YAML, NO_CLASS_NAMES, UNUSED_CLASS,
        MIXED_FORMAT, DUPLICATE_IMAGE, BLURRY_IMAGE, LOW_RESOLUTION, DARK_IMAGE,
        OVEREXPOSED_IMAGE, LOW_CONTRAST, EXCESSIVE_NOISE,
    }


@dataclass
class Issue:
    image_name: str
    image_path: str
    label_path: str
    issue_type: str
    severity: Severity
    description: str
    line_number: Optional[int] = None
    class_id: Optional[int] = None
    split: str = ""
    issue_id: int = field(default_factory=lambda: next(_ids))

    @property
    def category(self) -> str:
        return "file" if self.issue_type in IssueType.FILE_LEVEL else "annotation"
