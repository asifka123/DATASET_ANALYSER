"""Manual dataset setup: pick image/label folders and enter class names."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from PyQt6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QGridLayout, QLabel,
                             QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout)

from models.dataset import Dataset
from utils.yaml_utils import parse_names, read_yaml


class ManualDatasetDialog(QDialog):
    SPLITS = ("train", "val", "test")

    def __init__(self, parent=None, dataset: Optional[Dataset] = None, start_dir: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("Dataset setup")
        self.setMinimumWidth(720)
        self.start_dir = start_dir
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Choose the image and label folders for each split you have "
                             "(leave unused splits empty), then enter the class names."))
        grid = QGridLayout()
        for c, t in enumerate(("Split", "Images folder", "", "Labels folder", "")):
            grid.addWidget(QLabel(t), 0, c)
        self.edits = {}
        for r, sp in enumerate(self.SPLITS, 1):
            grid.addWidget(QLabel(sp), r, 0)
            for kind, col in (("img", 1), ("lab", 3)):
                e = QLineEdit()
                b = QPushButton("…")
                b.setFixedWidth(34)
                b.clicked.connect(lambda _=False, ed=e: self._browse(ed))
                grid.addWidget(e, r, col)
                grid.addWidget(b, r, col + 1)
                self.edits[(sp, kind)] = e
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        lay.addLayout(grid)
        lay.addWidget(QLabel("Class names (one per line, or comma-separated)"))
        self.names = QPlainTextEdit()
        self.names.setFixedHeight(110)
        lay.addWidget(self.names)
        row = QPushButton("Load class names from a data.yaml…")
        row.clicked.connect(self._load_yaml)
        lay.addWidget(row)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        if dataset:
            seen = set()
            for s in dataset.sources:
                if s.split in self.SPLITS and s.split not in seen:
                    seen.add(s.split)
                    self.edits[(s.split, "img")].setText(str(s.images_dir))
                    self.edits[(s.split, "lab")].setText(str(s.labels_dir or ""))
            self.names.setPlainText("\n".join(dataset.names))

    def _browse(self, edit: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select folder", edit.text() or self.start_dir)
        if d:
            edit.setText(d)

    def _load_yaml(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Select data.yaml", self.start_dir, "YAML (*.yaml *.yml)")
        if f:
            try:
                self.names.setPlainText("\n".join(parse_names(read_yaml(Path(f)))))
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, "data.yaml", f"Could not read the file:\n{e}")

    def _accept(self) -> None:
        if not any(self.edits[(sp, "img")].text().strip() for sp in self.SPLITS):
            QMessageBox.warning(self, "Dataset setup", "Select at least one images folder.")
            return
        self.accept()

    def result_data(self) -> Tuple[List[tuple], List[str]]:
        pairs = []
        for sp in self.SPLITS:
            img = self.edits[(sp, "img")].text().strip()
            lab = self.edits[(sp, "lab")].text().strip()
            if img:
                pairs.append((sp, Path(img), Path(lab) if lab else None))
        text = self.names.toPlainText().replace(",", "\n")
        return pairs, [n.strip() for n in text.splitlines() if n.strip()]
