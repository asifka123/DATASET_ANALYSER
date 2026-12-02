from __future__ import annotations

from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                             QFileDialog, QFormLayout, QHBoxLayout, QLineEdit, QPushButton, QWidget)

from config.settings import DUPLICATE_THRESHOLDS, Settings


class _PathEdit(QWidget):
    def __init__(self, value: str) -> None:
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(value)
        btn = QPushButton("Browse…")
        btn.clicked.connect(self._browse)
        lay.addWidget(self.edit, 1)
        lay.addWidget(btn)

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select folder", self.edit.text())
        if d:
            self.edit.setText(d)


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(520)
        self.s = settings
        form = QFormLayout(self)
        self.ds_dir = _PathEdit(settings.default_dataset_dir)
        self.ex_dir = _PathEdit(settings.default_export_dir)
        self.fmt = QComboBox(); self.fmt.addItems(["auto", "detection", "segmentation"])
        self.fmt.setCurrentText(settings.annotation_format)
        self.empty = QComboBox(); self.empty.addItems(["allowed", "warning", "error"])
        self.empty.setCurrentText(settings.empty_label_severity)
        self.missing = QComboBox(); self.missing.addItems(["warning", "error"])
        self.missing.setCurrentText(settings.missing_label_severity)
        self.thr = QComboBox(); self.thr.addItems(list(DUPLICATE_THRESHOLDS))
        self.thr.setCurrentText(settings.duplicate_threshold)
        self.exact = QCheckBox("Detect exact duplicates during scan (SHA-256)")
        self.exact.setChecked(settings.detect_exact_duplicates)
        self.near = QCheckBox("Detect near duplicates during scan (slower on large datasets)")
        self.near.setChecked(settings.detect_near_duplicates)
        self.min_box = QDoubleSpinBox(); self.min_box.setRange(0, 1000); self.min_box.setValue(settings.min_bbox_px)
        self.min_box.setSuffix(" px")
        self.min_poly = QDoubleSpinBox(); self.min_poly.setRange(0, 1e6); self.min_poly.setValue(settings.min_polygon_area_px)
        self.min_poly.setSuffix(" px²")
        self.max_ratio = QDoubleSpinBox(); self.max_ratio.setRange(0.1, 1.0); self.max_ratio.setSingleStep(0.05)
        self.max_ratio.setValue(settings.max_area_ratio)
        self.theme = QComboBox(); self.theme.addItems(["dark", "light"]); self.theme.setCurrentText(settings.theme)
        form.addRow("Default dataset directory", self.ds_dir)
        form.addRow("Default export directory", self.ex_dir)
        form.addRow("Annotation format", self.fmt)
        form.addRow("Empty label files", self.empty)
        form.addRow("Missing label files", self.missing)
        form.addRow("Duplicate threshold", self.thr)
        form.addRow("", self.exact)
        form.addRow("", self.near)
        form.addRow("Small bounding box warning", self.min_box)
        form.addRow("Small segmentation area warning", self.min_poly)
        form.addRow("Large object warning (fraction of image)", self.max_ratio)
        form.addRow("Theme", self.theme)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._save)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def _save(self) -> None:
        s = self.s
        s.default_dataset_dir = self.ds_dir.edit.text().strip()
        s.default_export_dir = self.ex_dir.edit.text().strip()
        s.annotation_format = self.fmt.currentText()
        s.empty_label_severity = self.empty.currentText()
        s.missing_label_severity = self.missing.currentText()
        s.duplicate_threshold = self.thr.currentText()
        s.detect_exact_duplicates = self.exact.isChecked()
        s.detect_near_duplicates = self.near.isChecked()
        s.min_bbox_px = self.min_box.value()
        s.min_polygon_area_px = self.min_poly.value()
        s.max_area_ratio = self.max_ratio.value()
        s.theme = self.theme.currentText()
        s.save()
        self.accept()
