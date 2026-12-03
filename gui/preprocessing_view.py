from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                             QListWidgetItem, QMessageBox, QPushButton, QScrollArea, QSpinBox,
                             QSplitter, QToolBox, QVBoxLayout, QWidget)

from core.image_preprocessor import (OPERATION_SPECS, SPEC_BY_NAME, OperationSpec, ParamSpec,
                                     apply_pipeline_batch, default_parameters, preview_record)
from core.pipeline_manager import PipelineOperation, ProcessingPipeline
from models.dataset import ImageRecord


def _rgb_to_pixmap(rgb: np.ndarray) -> QPixmap:
    h, w, ch = rgb.shape
    arr = np.ascontiguousarray(rgb)
    qimg = QImage(arr.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class PreprocessingView(QWidget):
    """4-panel Image Preprocessing workspace (Left: browser, Center: before/after, Right: ops, Bottom: pipeline)."""

    def __init__(self, ctx) -> None:
        super().__init__()
        self.setObjectName("page")
        self.ctx = ctx
        self.pipeline = ProcessingPipeline()
        self._filtered: List[ImageRecord] = []
        self._current_rec: Optional[ImageRecord] = None
        self._current_op: str = OPERATION_SPECS[0].name
        self._param_widgets: Dict[str, Any] = {}
        self._orig_pm: Optional[QPixmap] = None
        self._proc_pm: Optional[QPixmap] = None
        self._zoom: float = 0.0  # 0.0 = fit to view

        root = QVBoxLayout(self)
        hdr = QHBoxLayout()
        t = QLabel("Image Preprocessing"); t.setObjectName("h1")
        self.lbl_status = QLabel("Load a dataset to preprocess images non-destructively.")
        self.lbl_status.setObjectName("muted")
        hdr.addWidget(t); hdr.addSpacing(12); hdr.addWidget(self.lbl_status, 1)
        root.addLayout(hdr)

        # Main vertical splitter: Top (Left/Center/Right) + Bottom (Pipeline)
        vsplit = QSplitter(Qt.Orientation.Vertical)
        hsplit = QSplitter(Qt.Orientation.Horizontal)

        # ---- LEFT PANEL: image browser & batch selection ----
        left_w = QWidget()
        left_l = QVBoxLayout(left_w); left_l.setContentsMargins(0, 0, 4, 0)
        left_l.addWidget(QLabel("<b>Dataset Images</b>"))
        f_row = QHBoxLayout()
        self.f_split = QComboBox(); self.f_split.currentIndexChanged.connect(self.apply_filters)
        self.search = QLineEdit(); self.search.setPlaceholderText("Search filename…")
        self.search.textChanged.connect(self.apply_filters)
        f_row.addWidget(self.f_split); f_row.addWidget(self.search, 1)
        left_l.addLayout(f_row)

        self.img_list = QListWidget()
        self.img_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.img_list.currentRowChanged.connect(self._on_image_selected)
        left_l.addWidget(self.img_list, 1)

        sel_row = QHBoxLayout()
        b_all = QPushButton("Select All"); b_all.clicked.connect(self.img_list.selectAll)
        b_clr = QPushButton("Clear"); b_clr.clicked.connect(self.img_list.clearSelection)
        sel_row.addWidget(b_all); sel_row.addWidget(b_clr)
        left_l.addLayout(sel_row)
        left_w.setMinimumWidth(220)
        hsplit.addWidget(left_w)

        # ---- CENTER PANEL: before / after comparison ----
        center_w = QWidget()
        center_l = QVBoxLayout(center_w); center_l.setContentsMargins(4, 0, 4, 0)
        zbar = QHBoxLayout()
        self.b_fit = QPushButton("Fit"); self.b_fit.clicked.connect(lambda: self._set_zoom(0.0))
        self.b_100 = QPushButton("100%"); self.b_100.clicked.connect(lambda: self._set_zoom(1.0))
        self.b_zin = QPushButton("+"); self.b_zin.clicked.connect(lambda: self._step_zoom(1.25))
        self.b_zout = QPushButton("-"); self.b_zout.clicked.connect(lambda: self._step_zoom(0.8))
        self.chk_live = QCheckBox("Preview selected op"); self.chk_live.setChecked(True)
        self.chk_live.toggled.connect(self.update_preview)
        self.lbl_dims = QLabel("—"); self.lbl_dims.setObjectName("muted")
        for w in (self.b_fit, self.b_100, self.b_zin, self.b_zout, self.chk_live):
            zbar.addWidget(w)
        zbar.addStretch(1); zbar.addWidget(self.lbl_dims)
        center_l.addLayout(zbar)

        cmp_row = QHBoxLayout()
        self.orig_view = QLabel("Original"); self.orig_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.orig_view.setMinimumSize(220, 220)
        self.proc_view = QLabel("Processed"); self.proc_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.proc_view.setMinimumSize(220, 220)

        for title, lbl in (("Original", self.orig_view), ("Processed Preview", self.proc_view)):
            box = QGroupBox(title)
            bl = QVBoxLayout(box)
            sa = QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(lbl)
            bl.addWidget(sa)
            cmp_row.addWidget(box, 1)
        center_l.addLayout(cmp_row, 1)
        hsplit.addWidget(center_w)

        # ---- RIGHT PANEL: collapsible categories & parameters ----
        right_w = QWidget()
        right_l = QVBoxLayout(right_w); right_l.setContentsMargins(4, 0, 0, 0)
        right_l.addWidget(QLabel("<b>Operations</b>"))

        self.toolbox = QToolBox()
        by_cat: Dict[str, List[OperationSpec]] = defaultdict(list)
        for spec in OPERATION_SPECS:
            by_cat[spec.category].append(spec)
        for cat, specs in by_cat.items():
            lw = QListWidget()
            for s in specs:
                it = QListWidgetItem(s.label)
                it.setData(Qt.ItemDataRole.UserRole, s.name)
                lw.addItem(it)
            lw.itemClicked.connect(lambda item: self._select_operation(item.data(Qt.ItemDataRole.UserRole)))
            self.toolbox.addItem(lw, cat)
        right_l.addWidget(self.toolbox, 1)

        pbox = QGroupBox("Parameters")
        pl = QVBoxLayout(pbox)
        self.lbl_op_title = QLabel(SPEC_BY_NAME[self._current_op].label)
        self.lbl_op_title.setStyleSheet("font-weight: 600;")
        pl.addWidget(self.lbl_op_title)
        self.param_form_w = QWidget()
        self.param_form = QFormLayout(self.param_form_w)
        self.param_form.setContentsMargins(0, 4, 0, 4)
        psa = QScrollArea(); psa.setWidgetResizable(True); psa.setWidget(self.param_form_w)
        psa.setMinimumHeight(110); psa.setMaximumHeight(200)
        pl.addWidget(psa)

        op_btns = QHBoxLayout()
        self.b_add_op = QPushButton("Add to Pipeline"); self.b_add_op.setObjectName("primary")
        self.b_add_op.clicked.connect(self._add_current_op)
        self.b_reset_op = QPushButton("Reset"); self.b_reset_op.clicked.connect(self._reset_current_params)
        op_btns.addWidget(self.b_add_op); op_btns.addWidget(self.b_reset_op)
        pl.addLayout(op_btns)
        right_l.addWidget(pbox)
        right_w.setMinimumWidth(280)
        hsplit.addWidget(right_w)

        hsplit.setStretchFactor(0, 2)
        hsplit.setStretchFactor(1, 5)
        hsplit.setStretchFactor(2, 3)
        vsplit.addWidget(hsplit)

        # ---- BOTTOM PANEL: pipeline & batch execution ----
        bot_w = QGroupBox("Processing Pipeline & History")
        bot_l = QVBoxLayout(bot_w)
        self.pipe_list = QListWidget()
        self.pipe_list.setMaximumHeight(110)
        self.pipe_list.itemChanged.connect(self._on_pipe_item_toggled)
        bot_l.addWidget(self.pipe_list)

        pbar = QHBoxLayout()
        self.b_up = QPushButton("Up"); self.b_up.clicked.connect(lambda: self._move_pipe(-1))
        self.b_dn = QPushButton("Down"); self.b_dn.clicked.connect(lambda: self._move_pipe(1))
        self.b_rm = QPushButton("Remove"); self.b_rm.clicked.connect(self._remove_pipe)
        self.b_undo = QPushButton("Undo"); self.b_undo.clicked.connect(self._undo)
        self.b_redo = QPushButton("Redo"); self.b_redo.clicked.connect(self._redo)
        self.b_clr_pipe = QPushButton("Reset Pipeline"); self.b_clr_pipe.clicked.connect(self._reset_pipeline)
        self.b_save_json = QPushButton("Save JSON…"); self.b_save_json.clicked.connect(self._save_json)
        self.b_load_json = QPushButton("Load JSON…"); self.b_load_json.clicked.connect(self._load_json)
        self.b_apply_sel = QPushButton("Apply to Selected"); self.b_apply_sel.clicked.connect(lambda: self._apply_batch(False))
        self.b_apply_all = QPushButton("Apply to Dataset"); self.b_apply_all.setObjectName("primary")
        self.b_apply_all.clicked.connect(lambda: self._apply_batch(True))

        for b in (self.b_up, self.b_dn, self.b_rm, self.b_undo, self.b_redo,
                  self.b_clr_pipe, self.b_save_json, self.b_load_json):
            pbar.addWidget(b)
        pbar.addStretch(1)
        pbar.addWidget(self.b_apply_sel); pbar.addWidget(self.b_apply_all)
        bot_l.addLayout(pbar)
        vsplit.addWidget(bot_w)
        vsplit.setStretchFactor(0, 4)
        vsplit.setStretchFactor(1, 1)
        root.addWidget(vsplit, 1)

        self._build_param_controls(self._current_op)
        self.refresh()

    # ---- Operation parameters ----
    def _select_operation(self, op_name: str) -> None:
        if op_name not in SPEC_BY_NAME:
            return
        self._current_op = op_name
        self._build_param_controls(op_name)
        self.update_preview()

    def _build_param_controls(self, op_name: str) -> None:
        while self.param_form.rowCount():
            self.param_form.removeRow(0)
        self._param_widgets.clear()
        spec = SPEC_BY_NAME[op_name]
        self.lbl_op_title.setText(f"{spec.label} ({spec.category})")
        if not spec.params:
            self.param_form.addRow(QLabel("No adjustable parameters."))
            return
        for ps in spec.params:
            w = self._make_widget(ps)
            self._param_widgets[ps.name] = (ps, w)
            self.param_form.addRow(ps.label, w)

    def _make_widget(self, ps: ParamSpec):
        if ps.kind == "int":
            w = QSpinBox()
            w.setRange(int(ps.minimum), int(ps.maximum))
            w.setSingleStep(int(ps.step or 1))
            w.setValue(int(ps.default))
            w.valueChanged.connect(self.update_preview)
            return w
        if ps.kind == "float":
            w = QDoubleSpinBox()
            w.setRange(float(ps.minimum), float(ps.maximum))
            w.setSingleStep(float(ps.step or 0.1))
            w.setDecimals(2)
            w.setValue(float(ps.default))
            w.valueChanged.connect(self.update_preview)
            return w
        if ps.kind == "bool":
            w = QCheckBox()
            w.setChecked(bool(ps.default))
            w.toggled.connect(self.update_preview)
            return w
        if ps.kind == "choice":
            w = QComboBox()
            w.addItems(list(ps.choices))
            w.setCurrentText(str(ps.default))
            w.currentTextChanged.connect(self.update_preview)
            return w
        w = QLineEdit(str(ps.default))
        w.textChanged.connect(self.update_preview)
        return w

    def _current_params(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for name, (ps, w) in self._param_widgets.items():
            if ps.kind in ("int", "float"):
                val = w.value()
                if ps.kind == "int" and ps.odd_only and val % 2 == 0:
                    val += 1
                out[name] = val
            elif ps.kind == "bool":
                out[name] = w.isChecked()
            elif ps.kind == "choice":
                out[name] = w.currentText()
            else:
                out[name] = w.text()
        return out

    def _reset_current_params(self) -> None:
        self._build_param_controls(self._current_op)
        self.update_preview()

    def _add_current_op(self) -> None:
        self.pipeline.add(self._current_op, self._current_params(), enabled=True)
        self._refresh_pipeline_ui()
        self.update_preview()

    # ---- Pipeline UI ----
    def _refresh_pipeline_ui(self) -> None:
        self.pipe_list.blockSignals(True)
        self.pipe_list.clear()
        for idx, op in enumerate(self.pipeline.operations, 1):
            spec = SPEC_BY_NAME.get(op.name)
            label = spec.label if spec else op.name
            pstr = ", ".join(f"{k}={v}" for k, v in op.parameters.items())
            txt = f"{idx}. {label}" + (f"  ({pstr})" if pstr else "")
            it = QListWidgetItem(txt)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if op.enabled else Qt.CheckState.Unchecked)
            self.pipe_list.addItem(it)
        self.pipe_list.blockSignals(False)
        self.b_undo.setEnabled(self.pipeline.can_undo)
        self.b_redo.setEnabled(self.pipeline.can_redo)
        if self.ctx.dataset is not None:
            self.ctx.dataset.pipeline_config = self.pipeline.to_dict()

    def _on_pipe_item_toggled(self, item: QListWidgetItem) -> None:
        row = self.pipe_list.row(item)
        self.pipeline.set_enabled(row, item.checkState() == Qt.CheckState.Checked)
        self._refresh_pipeline_ui()
        self.update_preview()

    def _move_pipe(self, delta: int) -> None:
        row = self.pipe_list.currentRow()
        if row < 0:
            return
        if self.pipeline.move(row, row + delta):
            self._refresh_pipeline_ui()
            self.pipe_list.setCurrentRow(row + delta)
            self.update_preview()

    def _remove_pipe(self) -> None:
        row = self.pipe_list.currentRow()
        if row >= 0:
            self.pipeline.remove(row)
            self._refresh_pipeline_ui()
            self.update_preview()

    def _undo(self) -> None:
        if self.pipeline.undo():
            self._refresh_pipeline_ui()
            self.update_preview()

    def _redo(self) -> None:
        if self.pipeline.redo():
            self._refresh_pipeline_ui()
            self.update_preview()

    def _reset_pipeline(self) -> None:
        self.pipeline.reset()
        self._refresh_pipeline_ui()
        self.update_preview()

    def _save_json(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Save Pipeline Config", "pipeline.json", "JSON (*.json)")
        if p:
            self.pipeline.save_json(p)
            self.ctx.status(f"Saved pipeline configuration: {p}")

    def _load_json(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Load Pipeline Config", "", "JSON (*.json)")
        if not p:
            return
        try:
            self.pipeline = ProcessingPipeline.load_json(p)
            self._refresh_pipeline_ui()
            self.update_preview()
            self.ctx.status(f"Loaded pipeline configuration: {p}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Load Pipeline", f"Could not load JSON: {e}")

    # ---- Dataset & Preview ----
    def refresh(self) -> None:
        ds = self.ctx.dataset
        has_ds = ds is not None
        for b in (self.b_add_op, self.b_apply_sel, self.b_apply_all):
            b.setEnabled(has_ds)
        self.f_split.blockSignals(True)
        self.f_split.clear()
        self.f_split.addItem("All splits")
        if ds:
            self.f_split.addItems(ds.splits)
            if ds.pipeline_config and ds.pipeline_config.get("operations") and not self.pipeline.operations:
                self.pipeline = ProcessingPipeline.from_dict(ds.pipeline_config)
            self.lbl_status.setText(
                f"{len(ds.processed)} image(s) preprocessed in workspace."
                if ds.processed else "Original images are never modified."
            )
        else:
            self.lbl_status.setText("Load a dataset to preprocess images non-destructively.")
        self.f_split.blockSignals(False)
        self._refresh_pipeline_ui()
        self.apply_filters()

    def apply_filters(self) -> None:
        ds = self.ctx.dataset
        self.img_list.clear()
        self._filtered = []
        if not ds:
            self._current_rec = None
            self.orig_view.setText("No dataset loaded")
            self.proc_view.setText("No dataset loaded")
            return
        sp = self.f_split.currentText()
        q = self.search.text().strip().lower()
        for r in ds.records:
            if not r.image_path:
                continue
            if sp != "All splits" and r.split != sp:
                continue
            if q and q not in r.name.lower():
                continue
            self._filtered.append(r)
            mark = " [P]" if r.key in ds.processed else ""
            self.img_list.addItem(f"[{r.split}] {r.name}{mark}")
        if self._filtered:
            self.img_list.setCurrentRow(0)
        else:
            self._current_rec = None

    def _on_image_selected(self, row: int) -> None:
        if 0 <= row < len(self._filtered):
            self._current_rec = self._filtered[row]
            self.update_preview()

    def _set_zoom(self, z: float) -> None:
        self._zoom = z
        self._render_pixmaps()

    def _step_zoom(self, factor: float) -> None:
        self._zoom = 1.0 * factor if self._zoom == 0.0 else max(0.1, min(6.0, self._zoom * factor))
        self._render_pixmaps()

    def _render_pixmaps(self) -> None:
        for pm, lbl in ((self._orig_pm, self.orig_view), (self._proc_pm, self.proc_view)):
            if pm is None:
                continue
            if self._zoom == 0.0:
                target = lbl.parent().size() if lbl.parent() else lbl.size()
                w, h = max(160, target.width() - 12), max(160, target.height() - 12)
                lbl.setPixmap(pm.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            else:
                lbl.setPixmap(pm.scaled(
                    max(16, int(pm.width() * self._zoom)),
                    max(16, int(pm.height() * self._zoom)),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                ))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._zoom == 0.0:
            self._render_pixmaps()

    def update_preview(self) -> None:
        ds = self.ctx.dataset
        rec = self._current_rec
        if not ds or not rec or not rec.image_path:
            return
        extra = PipelineOperation(self._current_op, True, self._current_params()) if self.chk_live.isChecked() else None
        try:
            orig, proc, _ = preview_record(rec, ds, self.pipeline, extra)
            self._orig_pm = _rgb_to_pixmap(orig)
            self._proc_pm = _rgb_to_pixmap(proc)
            oh, ow = orig.shape[:2]
            ph, pw = proc.shape[:2]
            self.lbl_dims.setText(f"Original: {ow}×{oh}  →  Processed: {pw}×{ph}")
            self._render_pixmaps()
        except Exception as e:  # noqa: BLE001
            self.proc_view.setText(f"Preview error: {e}")

    def _apply_batch(self, entire_dataset: bool) -> None:
        ds = self.ctx.dataset
        if not ds:
            return
        if not self.pipeline.operations:
            QMessageBox.information(self, "Preprocessing", "Add at least one operation to the pipeline first.")
            return
        if entire_dataset:
            targets = [r for r in ds.records if r.image_path]
        else:
            rows = sorted({i.row() for i in self.img_list.selectedIndexes()})
            targets = [self._filtered[r] for r in rows if 0 <= r < len(self._filtered)]
        if not targets:
            QMessageBox.information(self, "Preprocessing", "Select at least one image.")
            return

        def job(progress, cancel):
            return apply_pipeline_batch(ds, targets, self.pipeline, progress, cancel)

        def done(res: dict):
            self.refresh()
            self.ctx.export.refresh()
            msg = f"Preprocessed {res['succeeded']}/{res['total']} image(s)."
            if res["failed"]:
                msg += f" ({len(res['failed'])} failed)"
            self.ctx.status(msg)
            QMessageBox.information(self, "Preprocessing complete", msg)

        self.ctx.run_task(job, f"Preprocessing {len(targets)} image(s)…", done)

