from __future__ import annotations

from pathlib import Path
from typing import Tuple

from PyQt6.QtWidgets import (QCheckBox, QFileDialog, QFrame, QGroupBox, QHBoxLayout, QLabel,
                             QMessageBox, QPlainTextEdit, QPushButton, QRadioButton,
                             QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from core.export_manager import ExportOptions, plan_export, run_export
from core.split_manager import (apply_resplit, counts_from_percentages, eligible_records,
                                plan_resplit, reset_splits, split_counts)
from core.statistics import compute_statistics


class EditSplitView(QWidget):
    def __init__(self, ctx) -> None:
        super().__init__()
        self.setObjectName("page")
        self.ctx = ctx
        self._syncing = False

        lay = QVBoxLayout(self)
        t = QLabel("Edit Split"); t.setObjectName("h1")
        lay.addWidget(t)
        sub = QLabel(
            "Redistribute images across train, val, and test splits by percentage or exact count. "
            "Changes apply in-memory without modifying the source folder; use Export to write a new copy."
        )
        sub.setWordWrap(True)
        lay.addWidget(sub)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        blay = QVBoxLayout(body)
        blay.setContentsMargins(0, 0, 0, 0)

        # ---- Current distribution ----
        cur_box = QGroupBox("Current split distribution")
        cur_lay = QHBoxLayout(cur_box)
        self.lbl_current = QLabel("Load a dataset to view current splits.")
        self.lbl_current.setWordWrap(True)
        cur_lay.addWidget(self.lbl_current)
        blay.addWidget(cur_box)

        # ---- Configuration ----
        cfg_box = QGroupBox("New split configuration")
        cfg_lay = QVBoxLayout(cfg_box)

        mode_row = QHBoxLayout()
        self.rb_pct = QRadioButton("By percentage (%)"); self.rb_pct.setChecked(True)
        self.rb_cnt = QRadioButton("By exact image count")
        self.rb_pct.toggled.connect(self._mode_changed)
        mode_row.addWidget(self.rb_pct); mode_row.addWidget(self.rb_cnt)
        mode_row.addSpacing(20)
        for label, vals in (("70 / 20 / 10", (70, 20, 10)),
                            ("80 / 10 / 10", (80, 10, 10)),
                            ("80 / 20 / 0", (80, 20, 0)),
                            ("60 / 20 / 20", (60, 20, 20))):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, v=vals: self._apply_preset(*v))
            mode_row.addWidget(b)
        mode_row.addStretch(1)
        cfg_lay.addLayout(mode_row)

        # Percentage inputs
        self.pct_row_w = QWidget()
        pct_row = QHBoxLayout(self.pct_row_w); pct_row.setContentsMargins(0, 4, 0, 4)
        self.p_train = self._spin(0, 100, 70, "%")
        self.p_val = self._spin(0, 100, 20, "%")
        self.p_test = self._spin(0, 100, 10, "%")
        for name, sp in (("Train:", self.p_train), ("Val:", self.p_val), ("Test:", self.p_test)):
            pct_row.addWidget(QLabel(name)); pct_row.addWidget(sp); pct_row.addSpacing(12)
        pct_row.addStretch(1)
        cfg_lay.addWidget(self.pct_row_w)

        # Exact count inputs
        self.cnt_row_w = QWidget()
        cnt_row = QHBoxLayout(self.cnt_row_w); cnt_row.setContentsMargins(0, 4, 0, 4)
        self.c_train = self._spin(0, 1_000_000, 0)
        self.c_val = self._spin(0, 1_000_000, 0)
        self.c_test = self._spin(0, 1_000_000, 0)
        for name, sp in (("Train:", self.c_train), ("Val:", self.c_val), ("Test:", self.c_test)):
            cnt_row.addWidget(QLabel(name)); cnt_row.addWidget(sp); cnt_row.addSpacing(12)
        cnt_row.addStretch(1)
        self.cnt_row_w.setVisible(False)
        cfg_lay.addWidget(self.cnt_row_w)

        # Shuffle + validation status
        opt_row = QHBoxLayout()
        self.chk_shuffle = QCheckBox("Shuffle images before splitting"); self.chk_shuffle.setChecked(True)
        self.chk_shuffle.toggled.connect(self._on_inputs_changed)
        self.seed_spin = self._spin(0, 999_999, 42)
        self.chk_shuffle.toggled.connect(self.seed_spin.setEnabled)
        self.lbl_valid = QLabel("")
        opt_row.addWidget(self.chk_shuffle)
        opt_row.addSpacing(12)
        opt_row.addWidget(QLabel("Seed:")); opt_row.addWidget(self.seed_spin)
        opt_row.addSpacing(20)
        opt_row.addWidget(self.lbl_valid, 1)
        cfg_lay.addLayout(opt_row)
        blay.addWidget(cfg_box)

        # ---- Preview ----
        pv_box = QGroupBox("Split preview")
        pv_lay = QVBoxLayout(pv_box)
        self.preview = QPlainTextEdit(); self.preview.setReadOnly(True)
        self.preview.setMinimumHeight(140)
        pv_lay.addWidget(self.preview)
        blay.addWidget(pv_box, 1)

        scroll.setWidget(body)
        lay.addWidget(scroll, 1)

        # ---- Action buttons ----
        btns = QHBoxLayout()
        self.b_apply = QPushButton("Apply Split"); self.b_apply.setObjectName("primary")
        self.b_apply.clicked.connect(self.apply_split)
        self.b_reset = QPushButton("Reset to Original")
        self.b_reset.clicked.connect(self.reset_to_original)
        self.b_export = QPushButton("Export Re-split Dataset…")
        self.b_export.clicked.connect(self.export_resplit)
        for b in (self.b_apply, self.b_reset, self.b_export):
            btns.addWidget(b)
        btns.addStretch(1)
        lay.addLayout(btns)

        self.refresh()

    def _spin(self, lo: int, hi: int, val: int, suffix: str = "") -> QSpinBox:
        sp = QSpinBox()
        sp.setRange(lo, hi)
        sp.setValue(val)
        if suffix:
            sp.setSuffix(suffix)
        sp.valueChanged.connect(self._on_inputs_changed)
        return sp

    def _apply_preset(self, tr: int, va: int, te: int) -> None:
        self._syncing = True
        try:
            self.rb_pct.setChecked(True)
            self.p_train.setValue(tr); self.p_val.setValue(va); self.p_test.setValue(te)
        finally:
            self._syncing = False
        self._mode_changed()

    def _mode_changed(self) -> None:
        pct_mode = self.rb_pct.isChecked()
        self.pct_row_w.setVisible(pct_mode)
        self.cnt_row_w.setVisible(not pct_mode)
        if not pct_mode and self.ctx.dataset is not None:
            total = len(eligible_records(self.ctx.dataset))
            if self.p_train.value() + self.p_val.value() + self.p_test.value() == 100:
                tr, va, te = counts_from_percentages(
                    total, self.p_train.value(), self.p_val.value(), self.p_test.value()
                )
                self._syncing = True
                try:
                    self.c_train.setValue(tr); self.c_val.setValue(va); self.c_test.setValue(te)
                finally:
                    self._syncing = False
        self._on_inputs_changed()

    def _target_counts(self, total: int) -> Tuple[int, int, int, str]:
        if self.rb_pct.isChecked():
            pt, pv, pte = self.p_train.value(), self.p_val.value(), self.p_test.value()
            s = pt + pv + pte
            if s != 100:
                return 0, 0, 0, f"Percentages must sum to 100% (currently {s}%)."
            tr, va, te = counts_from_percentages(total, pt, pv, pte)
            return tr, va, te, ""
        tr, va, te = self.c_train.value(), self.c_val.value(), self.c_test.value()
        s = tr + va + te
        if s != total:
            diff = total - s
            hint = f"{diff} remaining" if diff > 0 else f"{-diff} over total"
            return tr, va, te, f"Counts sum to {s} / {total} ({hint})."
        return tr, va, te, ""

    def _on_inputs_changed(self) -> None:
        if self._syncing:
            return
        self.update_preview()

    def refresh(self) -> None:
        ds = self.ctx.dataset
        has_ds = ds is not None
        for w in (self.b_apply, self.b_export, self.rb_pct, self.rb_cnt,
                  self.p_train, self.p_val, self.p_test,
                  self.c_train, self.c_val, self.c_test,
                  self.chk_shuffle):
            w.setEnabled(has_ds)
        self.seed_spin.setEnabled(has_ds and self.chk_shuffle.isChecked())
        self.b_reset.setEnabled(bool(ds and ds.original_splits))

        if not ds:
            self.lbl_current.setText("Load a dataset to view current splits.")
            self.lbl_valid.setText("")
            self.preview.setPlainText("No dataset loaded.")
            return

        recs = eligible_records(ds)
        total = len(recs)
        for sp in (self.c_train, self.c_val, self.c_test):
            sp.blockSignals(True)
            sp.setMaximum(max(total, 0))
            sp.blockSignals(False)

        counts = split_counts(ds)
        if not self.rb_pct.isChecked() and (self.c_train.value() + self.c_val.value() + self.c_test.value() == 0):
            self._syncing = True
            try:
                self.c_train.setValue(counts.get("train", 0))
                self.c_val.setValue(counts.get("val", 0))
                self.c_test.setValue(counts.get("test", 0))
            finally:
                self._syncing = False

        parts = [f"<b>Total images:</b> {total}"]
        for sp in ("train", "val", "test"):
            n = counts.get(sp, 0)
            pct = (100.0 * n / total) if total else 0.0
            parts.append(f"<b>{sp}:</b> {n} ({pct:.1f}%)")
        other = sum(v for k, v in counts.items() if k not in ("train", "val", "test"))
        if other:
            parts.append(f"<b>other/unsplit:</b> {other}")
        self.lbl_current.setText("   |   ".join(parts))
        self.update_preview()

    def update_preview(self) -> None:
        ds = self.ctx.dataset
        if not ds:
            return
        recs = eligible_records(ds)
        total = len(recs)
        tr, va, te, err = self._target_counts(total)
        if err:
            self.lbl_valid.setText(f"<span style='color:#ef4444'>{err}</span>")
            self.b_apply.setEnabled(False)
            self.preview.setPlainText(err)
            return

        self.lbl_valid.setText(f"<span style='color:#22c55e'>Valid: {tr} train / {va} val / {te} test (total {total})</span>")
        self.b_apply.setEnabled(total > 0)

        cur = split_counts(ds)
        seed = self.seed_spin.value() if self.chk_shuffle.isChecked() else None
        plan = plan_resplit(ds, tr, va, te, shuffle=self.chk_shuffle.isChecked(), seed=seed)
        moved = sum(1 for r in recs if plan.get(r.key) != r.split)
        lines = [
            f"Total images: {total}",
            f"Images that will change split: {moved}",
            "",
            f"{'Split':<10} {'Current':>10} {'New':>10} {'Delta':>10}",
            "-" * 44,
        ]
        for sp, new_n in (("train", tr), ("val", va), ("test", te)):
            old_n = cur.get(sp, 0)
            delta = new_n - old_n
            lines.append(f"{sp:<10} {old_n:>10} {new_n:>10} {delta:>+10}")
        other = sum(v for k, v in cur.items() if k not in ("train", "val", "test"))
        if other:
            lines.append(f"{'other':<10} {other:>10} {0:>10} {-other:>+10}")
        self.preview.setPlainText("\n".join(lines))

    def apply_split(self) -> None:
        ds = self.ctx.dataset
        if not ds:
            return
        total = len(eligible_records(ds))
        tr, va, te, err = self._target_counts(total)
        if err:
            QMessageBox.warning(self, "Edit Split", err)
            return
        seed = self.seed_spin.value() if self.chk_shuffle.isChecked() else None
        assignments = plan_resplit(ds, tr, va, te, shuffle=self.chk_shuffle.isChecked(), seed=seed)
        changed = apply_resplit(ds, assignments)
        if ds.scanned:
            ds.stats = compute_statistics(ds)
        self.ctx.refresh_all()
        self.ctx.status(
            f"Updated splits: {tr} train, {va} val, {te} test ({changed} image(s) reassigned)."
        )

    def reset_to_original(self) -> None:
        ds = self.ctx.dataset
        if not ds or not ds.original_splits:
            return
        restored = reset_splits(ds)
        if ds.scanned:
            ds.stats = compute_statistics(ds)
        self.ctx.refresh_all()
        self.ctx.status(f"Restored original splits ({restored} image(s) updated).")

    def export_resplit(self) -> None:
        ds = self.ctx.dataset
        if not ds:
            return
        default_out = ""
        if self.ctx.settings.default_export_dir:
            default_out = str(Path(self.ctx.settings.default_export_dir) / f"{ds.name}_resplit")
        out_dir = QFileDialog.getExistingDirectory(self, "Select output folder for re-split dataset", default_out)
        if not out_dir:
            return
        opts = ExportOptions(output_dir=out_dir, include_warnings=True,
                             exclude_errors=False, exclude_duplicates=False, include_empty=True)
        plan = plan_export(ds, opts)
        if not plan.included:
            QMessageBox.warning(self, "Export Re-split", "No images available to export.")
            return
        if QMessageBox.question(
            self, "Export Re-split",
            f"Export {len(plan.included)} images with the current splits to\n{out_dir}?"
        ) != QMessageBox.StandardButton.Yes:
            return
        self.ctx.run_task(
            lambda p, c: run_export(ds, plan, opts, p, c),
            "Exporting re-split dataset…",
            lambda s: QMessageBox.information(
                self, "Export finished",
                f"Exported {s['images_exported']} images to:\n{s['output']}"
            ),
            lambda e: QMessageBox.critical(self, "Export failed", str(e)),
        )

