"""Editing session for one image's annotations (undo/redo, save to working copy)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from config.settings import Settings
from core.annotation_validator import validate_record
from core.dataset_loader import working_dir
from models.annotation import Annotation
from models.dataset import Dataset, ImageRecord
from models.issue import Issue
from utils.label_utils import renumber, write_label_file


class AnnotationEditor:
    def __init__(self, dataset: Dataset, record: ImageRecord) -> None:
        self.dataset = dataset
        self.record = record
        self.anns: List[Annotation] = [a.copy() for a in dataset.effective_annotations(record)]
        self._undo: List[List[Annotation]] = []
        self._redo: List[List[Annotation]] = []
        self.modified = False

    # ---- undo / redo ----
    def _snapshot(self) -> List[Annotation]:
        return [a.copy() for a in self.anns]

    def push_undo(self) -> None:
        self._undo.append(self._snapshot())
        self._redo.clear()
        self.modified = True

    def pop_undo(self) -> None:
        if self._undo:
            self._undo.pop()
        self.modified = bool(self._undo)

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self._snapshot())
        self.anns = self._undo.pop()
        self.modified = True
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._snapshot())
        self.anns = self._redo.pop()
        self.modified = True
        return True

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    # ---- edits (each pushes one undo step) ----
    def change_class(self, idx: int, class_id: int) -> None:
        self.push_undo()
        a = self.anns[idx]
        a.class_id = class_id
        a.class_error = None

    def delete(self, idx: int) -> None:
        self.push_undo()
        del self.anns[idx]

    def set_bbox(self, idx: int, xc: float, yc: float, w: float, h: float) -> None:
        self.push_undo()
        a = self.anns[idx]
        a.kind, a.coords = "bbox", [xc, yc, w, h]

    def set_polygon(self, idx: int, coords: List[float]) -> None:
        self.push_undo()
        a = self.anns[idx]
        a.kind, a.coords = "polygon", list(coords)

    # ---- validation / persistence ----
    def validate(self, settings: Settings) -> List[Issue]:
        return validate_record(self.record, self.anns, self.dataset, settings)

    def save(self, settings: Settings) -> List[Issue]:
        """Store as an approved correction in the working copy and refresh issues."""
        renumber(self.anns)
        key = self.record.key
        self.dataset.corrections[key] = [a.copy() for a in self.anns]
        wd = working_dir(self.dataset)
        rel = f"{self.record.split}/{self.record.rel or self.record.stem}.txt"
        write_label_file(wd / rel, self.anns)
        index = wd / "index.json"
        try:
            mapping = json.loads(index.read_text(encoding="utf-8")) if index.is_file() else {}
        except (OSError, ValueError):
            mapping = {}
        mapping[key] = rel
        index.write_text(json.dumps(mapping, indent=1), encoding="utf-8")
        new = self.validate(settings)
        self.dataset.replace_annotation_issues(self.record, new)
        self.modified = False
        self._undo.clear()
        self._redo.clear()
        return new

    def revert_to_original(self) -> None:
        """Drop saved correction for this image (working copy only)."""
        self.dataset.corrections.pop(self.record.key, None)
        wd = working_dir(self.dataset)
        rel = f"{self.record.split}/{self.record.rel or self.record.stem}.txt"
        try:
            (wd / rel).unlink()
            index = wd / "index.json"
            mapping = json.loads(index.read_text(encoding="utf-8"))
            mapping.pop(self.record.key, None)
            index.write_text(json.dumps(mapping, indent=1), encoding="utf-8")
        except (OSError, ValueError):
            pass
        self.anns = [a.copy() for a in self.record.annotations]
        self._undo.clear()
        self._redo.clear()
        self.modified = False
