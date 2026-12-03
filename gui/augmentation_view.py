from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGroupBox,
                             QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea,
                             QSpinBox, QSplitter, QToolBox, QVBoxLayout, QWidget)

from core.augmentor import (AUG_METHODS, AugMethodSpec, AugSelection, AugmentationConfig,
                            augment_sample, draw_annotations_overlay, run_augmentation_batch)
from core.export_manager import ExportOptions, export_augmented_only
from models.dataset import ImageRecord


def _rgb_to_pixmap(rgb: np.ndarray) -> QPixmap:
    h, w, ch = rgb.shape
    arr = np.ascontiguousarray(rgb)
    qimg = QImage(arr.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class AugmentationView(QWidget):
    """Data Augmentation workspace powered by Albumentations with annotation sync."""

    def __init__(self, ctx) -> None:
        super().__init__()
        self.setObjectName("page")
        self.ctx = ctx
        self._method_controls: Dict[str, Tuple[QCheckBox, QDoubleSpinBox]] = {}
        self._records: List[ImageRecord] = []
        self._orig_pm: QPixmap | None = None
        self._aug_pm: QPixmap | None = None

        root = QVBoxLayout(self)
        hdr = QHBoxLayout()
        t = QLabel("Data Augmentation"); t.setObjectName("h1")
        self.lbl_info = QLabel("Albumentations-based augmentation with bounding box & polygon synchronization.")
        self.lbl_info.setObjectName("muted")
        hdr.addWidget(t); hdr.addSpacing(12); hdr.addWidget(self.lbl_info, 1)
        root.addLayout(hdr)

        split = QSplitter(Qt.Orientation.Horizontal)

        # ---- LEFT: Method selection + probabilities + global settings ----
        left_w = QWidget()
        left_l = QVBoxLayout(left_w); left_l.setContentsMargins(0, 0, 6, 0)

        g_box = QGroupBox("Global settings")
        gl = QVBoxLayout(g_box)
        r1 = QHBoxLayout()
        self.sp_intensity = QDoubleSpinBox(); self.sp_intensity.setRange(0.1, 1.0); self.sp_intensity.setSingleStep(0.1); self.sp_intensity.setValue(0.5)
        self.sp_copies = QSpinBox(); self.sp_copies.setRange(1, 20); self.sp_copies.setValue(2)
        self.sp_seed = QSpinBox(); self.sp_seed.setRange(0, 99999); self.sp_seed.setValue(42)
        r1.addWidget(QLabel("Intensity:")); r1.addWidget(self.sp_intensity)
        r1.addWidget(QLabel("Copies/img:")); r1.addWidget(self.sp_copies)
        r1.addWidget(QLabel("Seed:")); r1.addWidget(self.sp_seed)
        gl.addLayout(r1)

        self.chk_train_only = QCheckBox("Augment training split only (recommended — prevents val/test leakage)")
        self.chk_train_only.setChecked(True)
        gl.addWidget(self.chk_train_only)
        left_l.addWidget(g_box)

        left_l.addWidget(QLabel("<b>Augmentation Methods & Probabilities</b>"))
        self.toolbox = QToolBox()
        by_cat: Dict[str, List[AugMethodSpec]] = defaultdict(list)
        for m in AUG_METHODS:
            by_cat[m.category].append(m)
        for cat, specs in by_cat.items():
            page = QWidget()
            pl = QVBoxLayout(page)
            for m in specs:
                row = QHBoxLayout()
                chk = QCheckBox(m.label)
                prob = QDoubleSpinBox()
                prob.setRange(0.05, 1.0); prob.setSingleStep(0.05); prob.setDecimals(2); prob.setValue(m.default_p)
                prob.setPrefix("p=")
                prob.setFixedWidth(82)
                row.addWidget(chk, 1); row.addWidget(prob)
                pl.addLayout(row)
                self._method_controls[m.name] = (chk, prob)
            pl.addStretch(1)
            sa = QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(page)
            self.toolbox.addItem(sa, cat)
        left_l.addWidget(self.toolbox, 1)
        left_w.setMinimumWidth(330)
        split.addWidget(left_w)

        # ---- RIGHT: Sample preview with aligned annotations ----
        right_w = QWidget()
        right_l = QVBoxLayout(right_w); right_l.setContentsMargins(6, 0, 0, 0)
        pbar = QHBoxLayout()
        pbar.addWidget(QLabel("Sample image:"))
        self.cmb_sample = QComboBox()
        self.chk_overlay = QCheckBox("Show annotations"); self.chk_overlay.setChecked(True)
        self.b_preview = QPushButton("Generate Preview"); self.b_preview.clicked.connect(self.preview_sample)
        pbar.addWidget(self.cmb_sample, 1); pbar.addWidget(self.chk_overlay); pbar.addWidget(self.b_preview)
        right_l.addLayout(pbar)

        cmp_row = QHBoxLayout()
        self.orig_lbl = QLabel("Original"); self.orig_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.orig_lbl.setMinimumSize(220, 220)
        self.aug_lbl = QLabel("Augmented preview"); self.aug_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.aug_lbl.setMinimumSize(220, 220)
        for title, lbl in (("Original (with annotations)", self.orig_lbl), ("Augmented Sample", self.aug_lbl)):
            box = QGroupBox(title)
            bl = QVBoxLayout(box)
            sa = QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(lbl)
            bl.addWidget(sa)
            cmp_row.addWidget(box, 1)
        right_l.addLayout(cmp_row, 1)

        self.lbl_aug_stats = QLabel("No augmented images generated yet.")
        self.lbl_aug_stats.setObjectName("muted")
        right_l.addWidget(self.lbl_aug_stats)
        split.addWidget(right_w)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        root.addWidget(split, 1)

        # ---- BOTTOM ACTION BAR ----
        btns = QHBoxLayout()
        self.b_run = QPushButton("Generate Augmented Dataset"); self.b_run.setObjectName("primary")
        self.b_run.clicked.connect(self.run_augmentation)
        self.b_clear = QPushButton("Clear Augmented"); self.b_clear.clicked.connect(self.clear_augmented)
        self.b_export_aug = QPushButton("Export Augmented Separately…"); self.b_export_aug.clicked.connect(self.export_augmented)
        for b in (self.b_run, self.b_clear, self.b_export_aug):
            btns.addWidget(b)
        btns.addStretch(1)
        root.addLayout(btns)

        self.refresh()

    def config(self) -> AugmentationConfig:
        methods = {
            name: AugSelection(enabled=chk.isChecked(), probability=prob.value())
            for name, (chk, prob) in self._method_controls.items()
        }
        return AugmentationConfig(
            methods=methods,
            intensity=self.sp_intensity.value(),
            copies_per_image=self.sp_copies.value(),
            train_only=self.chk_train_only.isChecked(),
            seed=self.sp_seed.value(),
        )

    def refresh(self) -> None:
        ds = self.ctx.dataset
        has_ds = ds is not None
        for b in (self.b_preview, self.b_run):
            b.setEnabled(has_ds)
        self.b_clear.setEnabled(bool(ds and ds.augmented))
        self.b_export_aug.setEnabled(bool(ds and ds.augmented))

        self.cmb_sample.clear()
        self._records = []
        if ds:
            self._records = [r for r in ds.records if r.image_path and not r.unreadable]
            for r in self._records[:500]:
                self.cmb_sample.addItem(f"[{r.split}] {r.name}")
            self.lbl_aug_stats.setText(
                f"Augmented images in workspace: {len(ds.augmented)}"
                if ds.augmented else "No augmented images generated yet."
            )
        else:
            self.lbl_aug_stats.setText("Load a dataset to configure augmentation.")
            self.orig_lbl.setText("No dataset loaded")
            self.aug_lbl.setText("No dataset loaded")

    def _render_lbl(self, pm: QPixmap | None, lbl: QLabel) -> None:
        if pm is None:
            return
        target = lbl.parent().size() if lbl.parent() else lbl.size()
        w, h = max(160, target.width() - 12), max(160, target.height() - 12)
        lbl.setPixmap(pm.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render_lbl(self._orig_pm, self.orig_lbl)
        self._render_lbl(self._aug_pm, self.aug_lbl)

    def preview_sample(self) -> None:
        ds = self.ctx.dataset
        idx = self.cmb_sample.currentIndex()
        if not ds or idx < 0 or idx >= len(self._records):
            return
        rec = self._records[idx]
        cfg = self.config()
        rng = random.Random()
        try:
            from core.augmentor import _read_rgb
            orig = _read_rgb(ds.processed[rec.key].output_path if rec.key in ds.processed else rec.image_path)
            orig_anns = ds.processed[rec.key].annotations if rec.key in ds.processed else ds.effective_annotations(rec)
            aug_img, aug_anns, _ = augment_sample(rec, ds, cfg, self._records, rng)
            if self.chk_overlay.isChecked():
                orig = draw_annotations_overlay(orig, orig_anns, ds.names)
                aug_img = draw_annotations_overlay(aug_img, aug_anns, ds.names)
            self._orig_pm = _rgb_to_pixmap(orig)
            self._aug_pm = _rgb_to_pixmap(aug_img)
            self._render_lbl(self._orig_pm, self.orig_lbl)
            self._render_lbl(self._aug_pm, self.aug_lbl)
        except Exception as e:  # noqa: BLE001
            self.aug_lbl.setText(f"Preview error: {e}")

    def run_augmentation(self) -> None:
        ds = self.ctx.dataset
        if not ds:
            return
        cfg = self.config()
        if not any(v.enabled for v in cfg.methods.values()):
            QMessageBox.information(self, "Augmentation", "Select at least one augmentation method first.")
            return

        def job(progress, cancel):
            return run_augmentation_batch(ds, cfg, progress, cancel)

        def done(res: dict):
            self.refresh()
            self.ctx.export.refresh()
            msg = f"Generated {res['generated']} augmented image(s)."
            if res["failed"]:
                msg += f" ({len(res['failed'])} failed)"
            self.ctx.status(msg)
            QMessageBox.information(self, "Augmentation complete", msg)

        self.ctx.run_task(job, "Generating augmented dataset…", done)

    def clear_augmented(self) -> None:
        if self.ctx.dataset:
            self.ctx.dataset.augmented = []
            self.ctx.dataset.augmentation_config = {}
            self.refresh()
            self.ctx.export.refresh()
            self.ctx.status("Cleared augmented images from workspace.")

    def export_augmented(self) -> None:
        ds = self.ctx.dataset
        if not ds or not ds.augmented:
            return
        out_dir = QFileDialog.getExistingDirectory(
            self, "Select output folder for augmented dataset",
            self.ctx.settings.default_export_dir or ""
        )
        if not out_dir:
            return
        self.ctx.run_task(
            lambda p, c: export_augmented_only(ds, Path(out_dir), p, c),
            "Exporting augmented dataset…",
            lambda s: QMessageBox.information(
                self, "Export finished", f"Exported {s['images_exported']} augmented images to:\n{s['output']}"
            ),
            lambda e: QMessageBox.critical(self, "Export failed", str(e)),
        )

