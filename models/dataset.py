"""Dataset and image record models."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

from models.annotation import Annotation
from models.issue import Issue, Severity


@dataclass
class Source:
    """A (split, images folder, labels folder) triple."""
    split: str
    images_dir: Path
    labels_dir: Optional[Path]


@dataclass
class ImageRecord:
    stem: str
    split: str
    image_path: Optional[Path]
    label_path: Optional[Path]          # expected/actual label path
    label_exists: bool = False
    rel: str = ""                       # path relative to the source folder (no suffix)
    width: Optional[int] = None
    height: Optional[int] = None
    unreadable: bool = False
    annotations: List[Annotation] = field(default_factory=list)

    @property
    def key(self) -> str:
        return str(self.image_path or self.label_path)

    @property
    def name(self) -> str:
        return self.image_path.name if self.image_path else (
            self.label_path.name if self.label_path else self.stem)


@dataclass
class DuplicateGroup:
    kind: str                           # "exact" | "near"
    paths: List[str]
    distance: int = 0


@dataclass
class ProcessedRecord:
    """Tracks a non-destructive preprocessed image and its transformed annotations."""
    source_key: str
    output_path: Path
    width: int
    height: int
    annotations: List[Annotation] = field(default_factory=list)


@dataclass
class AugmentedRecord:
    """Tracks a generated augmented image (always linked to its source split)."""
    source_key: str
    split: str
    image_path: Path
    width: int
    height: int
    annotations: List[Annotation] = field(default_factory=list)
    applied_ops: List[str] = field(default_factory=list)


@dataclass
class Dataset:
    root: Path
    name: str
    names: List[str] = field(default_factory=list)
    sources: List[Source] = field(default_factory=list)
    records: List[ImageRecord] = field(default_factory=list)
    yaml_path: Optional[Path] = None
    fmt: str = "unknown"                # detection | segmentation | unknown
    fmt_mixed: bool = False
    structure_notes: List[tuple] = field(default_factory=list)   # (Severity, description)
    unsupported_files: List[tuple] = field(default_factory=list)  # (path, split)
    issues: List[Issue] = field(default_factory=list)
    duplicates: List[DuplicateGroup] = field(default_factory=list)
    duplicate_excluded: Set[str] = field(default_factory=set)
    excluded: Set[str] = field(default_factory=set)               # manual export exclusions
    corrections: Dict[str, List[Annotation]] = field(default_factory=dict)
    original_splits: Dict[str, str] = field(default_factory=dict)
    processed: Dict[str, ProcessedRecord] = field(default_factory=dict)
    augmented: List[AugmentedRecord] = field(default_factory=list)
    pipeline_config: dict = field(default_factory=lambda: {"operations": []})
    augmentation_config: dict = field(default_factory=dict)
    quality_metrics: Dict[str, dict] = field(default_factory=dict)
    stats: Optional[dict] = None
    scanned: bool = False

    # ---- helpers ----
    @property
    def splits(self) -> List[str]:
        order = {"train": 0, "val": 1, "test": 2}
        return sorted({r.split for r in self.records}, key=lambda s: (order.get(s, 9), s))

    def effective_annotations(self, rec: ImageRecord) -> List[Annotation]:
        return self.corrections.get(rec.key, rec.annotations)

    def issues_by_key(self) -> Dict[str, List[Issue]]:
        out: Dict[str, List[Issue]] = defaultdict(list)
        for i in self.issues:
            out[i.image_path].append(i)
        return out

    def record_issues(self, rec: ImageRecord) -> List[Issue]:
        return [i for i in self.issues if i.image_path == rec.key]

    def replace_annotation_issues(self, rec: ImageRecord, new: List[Issue]) -> None:
        self.issues = [i for i in self.issues
                       if not (i.image_path == rec.key and i.category == "annotation")]
        self.issues.extend(new)

    def counts(self) -> Dict[Severity, int]:
        c = {s: 0 for s in Severity}
        for i in self.issues:
            c[i.severity] += 1
        return c
