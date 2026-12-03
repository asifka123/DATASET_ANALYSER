from __future__ import annotations

from pathlib import Path

from PyQt6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFrame, QGroupBox, QHBoxLayout,
                             QLabel, QLineEdit, QListWidget, QMessageBox, QPlainTextEdit,
                             QPushButton, QScrollArea, QVBoxLayout, QWidget)

from core.export_manager import EXPORT_FORMATS, EXPORT_SOURCES, ExportOptions, plan_export, run_export
from core.report_generator import generate_excel, generate_html


class ExportView(QWidget):
    def __init__(self, ctx) -> None:
        super().__init__()
        self.setObjectName("page")
        self.ctx = ctx
        lay = QVBoxLayout(self)
        t = QLabel("Export"); t.setObjectName("h1")
        lay.addWidget(t)
        lay.addWidget(QLabel("Export a cleaned copy of the dataset. The original dataset is never modified."))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        blay = QVBoxLayout(body)
        blay.setContentsMargins(0, 0, 0, 0)

        g = QGroupBox("Options"); gl = QVBoxLayout(g)
        self.c_warn = QCheckBox("Include images with warnings"); self.c_warn.setChecked(True)
        self.c_err = QCheckBox("Exclude images with errors"); self.c_err.setChecked(True)
        self.c_dup = QCheckBox("Exclude duplicate images (keeps your chosen image per group, otherwise the first)")
        self.c_empty = QCheckBox("Include empty / background images"); self.c_empty.setChecked(True)
        for c in (self.c_warn, self.c_err, self.c_dup, self.c_empty):
            gl.addWidget(c); c.toggled.connect(self.update_preview)
        fmt_row = QHBoxLayout()
        self.cmb_fmt = QComboBox()
        for k, label in EXPORT_FORMATS:
            self.cmb_fmt.addItem(label, k)
        self.cmb_src = QComboBox()
        for k, label in EXPORT_SOURCES:
            self.cmb_src.addItem(label, k)
        self.cmb_fmt.currentIndexChanged.connect(self.update_preview)
        self.cmb_src.currentIndexChanged.connect(self.update_preview)
        fmt_row.addWidget(QLabel("Export format:")); fmt_row.addWidget(self.cmb_fmt, 1)
        fmt_row.addSpacing(12)
        fmt_row.addWidget(QLabel("Source:")); fmt_row.addWidget(self.cmb_src, 1)
        gl.addLayout(fmt_row)
        blay.addWidget(g)
        row = QHBoxLayout()
        self.out = QLineEdit(); self.out.setPlaceholderText("Output folder (should be empty)…")
        b = QPushButton("Browse…"); b.clicked.connect(self._browse)
        row.addWidget(QLabel("Output folder")); row.addWidget(self.out, 1); row.addWidget(b)
        blay.addLayout(row)
        mid = QHBoxLayout()
        pv = QGroupBox("Export preview"); pl = QVBoxLayout(pv)
        self.preview = QPlainTextEdit(); self.preview.setReadOnly(True)
        self.preview.setMinimumHeight(140)
        pl.addWidget(self.preview)
        ex = QGroupBox("Images manually excluded"); el = QVBoxLayout(ex)
        self.ex_list = QListWidget()
        self.ex_list.setMinimumHeight(110)
        self.ex_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.b_unex = QPushButton("Include selected again"); self.b_unex.clicked.connect(self._unexclude)
        el.addWidget(self.ex_list); el.addWidget(self.b_unex)
        mid.addWidget(pv, 3); mid.addWidget(ex, 2)
        blay.addLayout(mid, 1)

        scroll.setWidget(body)
        lay.addWidget(scroll, 1)

        btns = QHBoxLayout()
        self.b_export = QPushButton("Export cleaned dataset"); self.b_export.setObjectName("primary")
        self.b_export.clicked.connect(self.start_export)
        self.b_xlsx = QPushButton("Excel report…"); self.b_xlsx.clicked.connect(lambda: self._report("xlsx"))
        self.b_html = QPushButton("HTML report…"); self.b_html.clicked.connect(lambda: self._report("html"))
        for x in (self.b_export, self.b_xlsx, self.b_html):
            btns.addWidget(x)
        btns.addStretch(1)
        lay.addLayout(btns)
        self.refresh()

    def options(self) -> ExportOptions:
        return ExportOptions(
            self.out.text().strip(),
            self.c_warn.isChecked(),
            self.c_err.isChecked(),
            self.c_dup.isChecked(),
            self.c_empty.isChecked(),
            export_format=self.cmb_fmt.currentData() or "yolo_auto",
            source_mode=self.cmb_src.currentData() or "original",
        )

    def refresh(self) -> None:
        ds = self.ctx.dataset
        if ds and not self.out.text() and self.ctx.settings.default_export_dir:
            self.out.setText(str(Path(self.ctx.settings.default_export_dir) / f"{ds.name}_clean"))
        self.ex_list.clear()
        if ds:
            names = {r.key: r.name for r in ds.records}
            for k in sorted(ds.excluded):
                self.ex_list.addItem(f"{names.get(k, k)}   —   {k}")
        for x in (self.b_export, self.b_xlsx, self.b_html):
            x.setEnabled(bool(ds and ds.scanned))
        self.b_unex.setEnabled(bool(ds and ds.excluded))
        self.update_preview()

    def update_preview(self) -> None:
        ds = self.ctx.dataset
        if not ds or not ds.scanned:
            self.preview.setPlainText("Scan the dataset first to preview the export.")
            return
        opts = self.options()
        plan = plan_export(ds, opts)
        aug_n = len(ds.augmented) if opts.source_mode in ("augmented", "preprocessed_augmented") else 0
        proc_n = sum(1 for i in plan.included if i.record.key in ds.processed) if opts.source_mode in ("preprocessed", "preprocessed_augmented") else 0
        lines = [
            f"Export format: {self.cmb_fmt.currentText()}   |   Source: {self.cmb_src.currentText()}",
            f"Base images that will be exported: {len(plan.included)}",
            f"  of which with corrected labels: {sum(i.corrected for i in plan.included)}",
        ]
        if proc_n:
            lines.append(f"  of which preprocessed: {proc_n}")
        if aug_n:
            lines.append(f"Augmented images included: {aug_n}")
        lines.append(f"Images excluded: {len(plan.excluded)}")
        lines += [f"  - {k}: {v}" for k, v in sorted(plan.summary().items())]
        per = {}
        for i in plan.included:
            per[i.record.split] = per.get(i.record.split, 0) + 1
        if aug_n:
            for ar in ds.augmented:
                per[ar.split] = per.get(ar.split, 0) + 1
        lines.append("Per split: " + (", ".join(f"{k}={v}" for k, v in per.items()) or "-"))
        lines.append("Metadata: processing_config.json, augmentation_config.json, dataset_stats.json, quality_report.json, export_summary.json/txt")
        self.preview.setPlainText("\n".join(lines))

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select output folder", self.out.text() or self.ctx.settings.default_export_dir)
        if d:
            self.out.setText(d)

    def _unexclude(self) -> None:
        ds = self.ctx.dataset
        for it in self.ex_list.selectedItems():
            ds.excluded.discard(it.text().split("   —   ", 1)[1])
        self.ctx.excluded_changed()

    def start_export(self) -> None:
        ds, opts = self.ctx.dataset, self.options()
        if not opts.output_dir:
            QMessageBox.warning(self, "Export", "Choose an output folder first."); return
        plan = plan_export(ds, opts)
        aug_n = len(ds.augmented) if opts.source_mode in ("augmented", "preprocessed_augmented") else 0
        total_out = len(plan.included) + aug_n
        if total_out == 0:
            QMessageBox.warning(self, "Export", "No images would be exported with these options."); return
        if QMessageBox.question(self, "Export", f"Export {total_out} images to\n{opts.output_dir}?") \
                != QMessageBox.StandardButton.Yes:
            return
        self.ctx.run_task(lambda p, c: run_export(ds, plan, opts, p, c), "Exporting dataset…",
                          lambda s: QMessageBox.information(
                              self, "Export finished",
                              f"Exported {s['images_exported']} images ({s['labels_corrected']} corrected labels).\n"
                              f"Excluded {s['images_excluded']}.\n\n{s['output']}"),
                          lambda e: QMessageBox.critical(self, "Export failed", str(e)))

    def _report(self, kind: str) -> None:
        ds = self.ctx.dataset
        base = Path(self.ctx.settings.default_export_dir or ".")
        f, _ = QFileDialog.getSaveFileName(
            self, "Save report", str(base / f"{ds.name}_report.{kind}"),
            "Excel workbook (*.xlsx)" if kind == "xlsx" else "HTML report (*.html)")
        if not f:
            return
        gen = generate_excel if kind == "xlsx" else generate_html
        self.ctx.run_task(lambda p, c: gen(ds, f, ds.stats) or f, "Generating report…",
                          lambda path: self.ctx.status(f"Report saved: {path}"),
                          lambda e: QMessageBox.critical(self, "Report failed", str(e)))
