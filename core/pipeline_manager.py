"""Processing pipeline manager with undo/redo and JSON persistence."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from core.dataset_loader import working_dir
from models.dataset import Dataset


@dataclass
class PipelineOperation:
    name: str
    enabled: bool = True
    parameters: Dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "PipelineOperation":
        return PipelineOperation(self.name, self.enabled, copy.deepcopy(self.parameters))

    def to_dict(self) -> dict:
        return {"name": self.name, "enabled": self.enabled, "parameters": copy.deepcopy(self.parameters)}

    @classmethod
    def from_dict(cls, data: dict) -> "PipelineOperation":
        return cls(
            name=str(data["name"]),
            enabled=bool(data.get("enabled", True)),
            parameters=dict(data.get("parameters") or {}),
        )


class ProcessingPipeline:
    """Ordered, undoable list of preprocessing operations."""

    def __init__(self, operations: List[PipelineOperation] | None = None) -> None:
        self.operations: List[PipelineOperation] = [op.copy() for op in (operations or [])]
        self._undo: List[List[PipelineOperation]] = []
        self._redo: List[List[PipelineOperation]] = []

    def _snapshot(self) -> None:
        self._undo.append([op.copy() for op in self.operations])
        self._redo.clear()

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def add(self, name: str, parameters: Dict[str, Any] | None = None, enabled: bool = True) -> int:
        self._snapshot()
        self.operations.append(PipelineOperation(name, enabled, copy.deepcopy(parameters or {})))
        return len(self.operations) - 1

    def remove(self, index: int) -> None:
        if 0 <= index < len(self.operations):
            self._snapshot()
            self.operations.pop(index)

    def move(self, index: int, new_index: int) -> bool:
        if not (0 <= index < len(self.operations)) or not (0 <= new_index < len(self.operations)):
            return False
        if index == new_index:
            return False
        self._snapshot()
        op = self.operations.pop(index)
        self.operations.insert(new_index, op)
        return True

    def set_enabled(self, index: int, enabled: bool) -> None:
        if 0 <= index < len(self.operations) and self.operations[index].enabled != enabled:
            self._snapshot()
            self.operations[index].enabled = enabled

    def update_parameters(self, index: int, parameters: Dict[str, Any]) -> None:
        if 0 <= index < len(self.operations):
            self._snapshot()
            self.operations[index].parameters = copy.deepcopy(parameters)

    def reset(self) -> None:
        if self.operations:
            self._snapshot()
            self.operations.clear()

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append([op.copy() for op in self.operations])
        self.operations = self._undo.pop()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append([op.copy() for op in self.operations])
        self.operations = self._redo.pop()
        return True

    def to_dict(self) -> dict:
        return {"operations": [op.to_dict() for op in self.operations]}

    @classmethod
    def from_dict(cls, data: dict) -> "ProcessingPipeline":
        ops = [PipelineOperation.from_dict(x) for x in data.get("operations", [])]
        return cls(ops)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "ProcessingPipeline":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def workspace_subdirs(dataset: Dataset) -> Dict[str, Path]:
    """Return non-destructive working subdirectories for a dataset."""
    base = working_dir(dataset)
    dirs = {
        "root": base,
        "processed": base / "processed",
        "augmented": base / "augmented",
        "exports": base / "exports",
        "reports": base / "reports",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs

