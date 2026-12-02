from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PIL import Image
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QPolygonF,
                         QShortcut)
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame,
                             QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout, QLabel,
                             QListWidget, QListWidgetItem, QMessageBox, QPushButton, QVBoxLayout,
                             QWidget)

from core.annotation_editor import AnnotationEditor
from core.annotation_validator import resolve_format, validate_annotation
from gui.styles import class_color, severity_color
from models.annotation import Annotation
from models.dataset import ImageRecord
from models.issue import Severity

HANDLE_PX = 9


def load_qimage(path) -> QImage:
    img = QImage(str(path))
    if not img.isNull():
        return img
    try:  # Pillow fallback (e.g. TIFF/WEBP when Qt plugins are missing)
        with Image.open(path) as im:
            im = im.convert("RGBA")
            data = im.tobytes("raw", "RGBA")
            q = QImage(data, im.width, im.height, QImage.Format.Format_RGBA8888)
            return q.copy()
    except Exception:  # noqa: BLE001
        return QImage()


class CanvasView(QGraphicsView):
    selection_changed = pyqtSignal(int)
    drag_started = pyqtSignal()
    drag_finished = pyqtSignal(bool)
    zoom_changed = pyqtSignal(float)

    def __init__(self) -> None:
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor("#14161a"))
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.anns: List[Annotation] = []
        self.names: List[str] = []
        self.bad: Dict[int, Severity] = {}
        self.sel = -1
        self.W = self.H = 0
        self.pix = None
        self.show_boxes = self.show_labels = self.show_masks = self.show_outlines = True
        self._mode: Optional[str] = None
        self._pan: Optional[QPointF] = None
        self._moved = False
        self._fit_mode = True

    # ---- image / transform ----
    def set_image(self, img: QImage) -> None:
        self.scene().clear()
        self.pix = None
        if img.isNull():
            self.W = self.H = 0
            self.scene().setSceneRect(QRectF(0, 0, 10, 10))
            return
        self.pix = self.scene().addPixmap(QPixmap.fromImage(img))
        self.W, self.H = img.width(), img.height()
        self.scene().setSceneRect(QRectF(0, 0, self.W, self.H))
        self.fit()

    def fit(self) -> None:
        if self.pix:
            self.resetTransform()
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._fit_mode = True
            self.zoom_changed.emit(self.transform().m11())

    def reset_zoom(self) -> None:
        self.resetTransform()
        self._fit_mode = False
        self.zoom_changed.emit(1.0)

    def zoom(self, factor: float) -> None:
        if not self.pix:
            return
        cur = self.transform().m11()
        new = max(0.02, min(cur * factor, 64))
        self.scale(new / cur, new / cur)
        self._fit_mode = False
        self.zoom_changed.emit(new)

    def wheelEvent(self, e) -> None:
        self.zoom(1.15 if e.angleDelta().y() > 0 else 1 / 1.15)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if self._fit_mode and self.pix:
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self.zoom_changed.emit(self.transform().m11())

    # ---- drawing ----
    def drawForeground(self, p: QPainter, rect) -> None:
        if not self.pix:
            return
        W, H = self.W, self.H
        labels = []
        for i, a in enumerate(self.anns):
            if not a.renderable:
                continue
            col = class_color(a.class_id)
            sel = i == self.sel
            pen = QPen(col, 3 if sel else 2)
            pen.setCosmetic(True)
            if i in self.bad:
                pen = QPen(severity_color(self.bad[i].value), 3 if sel else 2, Qt.PenStyle.DashLine)
                pen.setCosmetic(True)
            fill = QColor(col.red(), col.green(), col.blue(), 110 if sel else 60)
            if a.kind == "bbox":
                x0, y0, x1, y1 = a.bbox_xyxy()
                r = QRectF(x0 * W, y0 * H, (x1 - x0) * W, (y1 - y0) * H)
                if self.show_boxes or sel:
                    p.setPen(pen)
                    p.setBrush(fill if sel else Qt.BrushStyle.NoBrush)
                    p.drawRect(r)
                    anchor = r.topLeft()
                else:
                    continue
            else:
                poly = QPolygonF([QPointF(x * W, y * H) for x, y in a.points()])
                p.setBrush(fill if (self.show_masks or sel) else Qt.BrushStyle.NoBrush)
                p.setPen(pen if (self.show_outlines or sel) else Qt.PenStyle.NoPen)
                if not (self.show_masks or self.show_outlines or sel):
                    continue
                p.drawPolygon(poly)
                anchor = poly.boundingRect().topLeft()
            labels.append((i, anchor, col))
        p.save()
        p.resetTransform()
        f = QFont(); f.setPointSize(9); f.setBold(True)
        p.setFont(f)
        fm = p.fontMetrics()
        if self.show_labels:
            for i, anchor, col in labels:
                a = self.anns[i]
                name = self.names[a.class_id] if 0 <= a.class_id < len(self.names) else (
                    f"class {a.class_id}" if a.class_id >= 0 else "?")
                pt = self.mapFromScene(anchor)
                w = fm.horizontalAdvance(name) + 8
                r = QRectF(pt.x(), pt.y() - fm.height() - 2, w, fm.height() + 2)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(col)
                p.drawRect(r)
                p.setPen(QColor("#101010"))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, name)
        if 0 <= self.sel < len(self.anns):
            for _, sp in self._handles(self.sel):
                vp = self.mapFromScene(sp)
                p.setPen(QPen(QColor("#ffffff"), 1))
                p.setBrush(QColor("#1d6fe0"))
                p.drawRect(QRectF(vp.x() - 4, vp.y() - 4, 8, 8))
        p.restore()

    # ---- geometry helpers ----
    def _handles(self, idx: int) -> List[Tuple[str, QPointF]]:
        a = self.anns[idx]
        if not a.renderable:
            return []
        if a.kind == "bbox":
            x0, y0, x1, y1 = a.bbox_xyxy()
            W, H = self.W, self.H
            return [("tl", QPointF(x0 * W, y0 * H)), ("tr", QPointF(x1 * W, y0 * H)),
                    ("bl", QPointF(x0 * W, y1 * H)), ("br", QPointF(x1 * W, y1 * H))]
        return [(f"v{k}", QPointF(x * self.W, y * self.H)) for k, (x, y) in enumerate(a.points())]

    def _hit_handle(self, ev_pos) -> Optional[str]:
        if not (0 <= self.sel < len(self.anns)):
            return None
        best, name = HANDLE_PX + 1, None
        for n, sp in self._handles(self.sel):
            vp = self.mapFromScene(sp)
            d = max(abs(vp.x() - ev_pos.x()), abs(vp.y() - ev_pos.y()))
            if d <= HANDLE_PX and d < best:
                best, name = d, n
        return name

    def _hit_test(self, sp: QPointF) -> int:
        nx, ny = sp.x() / max(self.W, 1), sp.y() / max(self.H, 1)
        hits = []
        for i, a in enumerate(self.anns):
            if not a.renderable:
                continue
            if a.kind == "bbox":
                x0, y0, x1, y1 = a.bbox_xyxy()
                if x0 <= nx <= x1 and y0 <= ny <= y1:
                    hits.append((a.area(), i))
            else:
                poly = QPolygonF([QPointF(x, y) for x, y in a.points()])
                if poly.containsPoint(QPointF(nx, ny), Qt.FillRule.OddEvenFill):
                    hits.append((a.area(), i))
        return min(hits)[1] if hits else -1

    # ---- mouse ----
    def mousePressEvent(self, e) -> None:
        if e.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan = e.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if e.button() != Qt.MouseButton.LeftButton or not self.pix:
            return super().mousePressEvent(e)
        sp = self.mapToScene(e.position().toPoint())
        h = self._hit_handle(e.position())
        if h:
            self._begin(("handle", h), sp)
            return
        hit = self._hit_test(sp)
        if hit >= 0 and hit == self.sel:
            self._begin(("move", ""), sp)
        elif hit != self.sel:
            self.sel = hit
            self.selection_changed.emit(hit)
            self.viewport().update()

    def _begin(self, mode, sp: QPointF) -> None:
        self._mode = mode
        self._p0 = sp
        self._moved = False
        a = self.anns[self.sel]
        self._orig = list(a.coords)
        self._orig_bounds = a.bbox_xyxy()
        self.drag_started.emit()

    def mouseMoveEvent(self, e) -> None:
        if self._pan is not None:
            d = e.position() - self._pan
            self._pan = e.position()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - d.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - d.y()))
            return
        if self._mode and 0 <= self.sel < len(self.anns):
            sp = self.mapToScene(e.position().toPoint())
            self._apply(sp)
            self._moved = True
            self.viewport().update()
            return
        if self.pix and self.sel >= 0:
            self.setCursor(Qt.CursorShape.CrossCursor if self._hit_handle(e.position())
                           else Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        if self._pan is not None:
            self._pan = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        if self._mode:
            self._mode = None
            self.drag_finished.emit(self._moved)
            return
        super().mouseReleaseEvent(e)

    def _apply(self, sp: QPointF) -> None:
        a = self.anns[self.sel]
        W, H = max(self.W, 1), max(self.H, 1)
        kind, which = self._mode
        clamp = lambda v: max(0.0, min(1.0, v))   # noqa: E731
        if kind == "move":
            dx, dy = (sp.x() - self._p0.x()) / W, (sp.y() - self._p0.y()) / H
            x0, y0, x1, y1 = self._orig_bounds
            if x1 - x0 <= 1:
                dx = max(-x0, min(dx, 1 - x1))
            if y1 - y0 <= 1:
                dy = max(-y0, min(dy, 1 - y1))
            if a.kind == "bbox":
                a.coords = [self._orig[0] + dx, self._orig[1] + dy, self._orig[2], self._orig[3]]
            else:
                a.coords = [c + (dx if i % 2 == 0 else dy) for i, c in enumerate(self._orig)]
            return
        nx, ny = clamp(sp.x() / W), clamp(sp.y() / H)
        if a.kind == "bbox":
            x0, y0, x1, y1 = self._orig_bounds
            fx = x1 if "l" in which else x0     # fixed opposite corner
            fy = y1 if "t" in which else y0
            lo_x, hi_x = sorted((fx, nx)); lo_y, hi_y = sorted((fy, ny))
            hi_x, hi_y = max(hi_x, lo_x + 1e-4), max(hi_y, lo_y + 1e-4)
            a.coords = [(lo_x + hi_x) / 2, (lo_y + hi_y) / 2, hi_x - lo_x, hi_y - lo_y]
        else:
            k = int(which[1:])
            c = list(self._orig)
            c[2 * k], c[2 * k + 1] = nx, ny
            a.coords = c


class AnnotationViewer(QWidget):
    changed = pyqtSignal()         # annotations/issues changed (refresh other pages)

    def __init__(self, ctx) -> None:
        super().__init__()
        self.setObjectName("page")
        self.ctx = ctx
        self.seq: List[ImageRecord] = []
        self.idx = -1
        self.editor: Optional[AnnotationEditor] = None
        self.findings: List[List[tuple]] = []
        self._bad_cycle = -1
        root = QHBoxLayout(self)

        # ---- left: toolbar + canvas ----
        left = QVBoxLayout()
        bar = QHBoxLayout()
        self.b_first, self.b_prev, self.b_next, self.b_last = (QPushButton(t) for t in ("⏮", "◀", "▶", "⏭"))
        self.b_first.clicked.connect(lambda: self.goto(0))
        self.b_prev.clicked.connect(lambda: self.goto(self.idx - 1))
        self.b_next.clicked.connect(lambda: self.goto(self.idx + 1))
        self.b_last.clicked.connect(lambda: self.goto(len(self.seq) - 1))
        for b, tip in ((self.b_first, "First (Home)"), (self.b_prev, "Previous (←)"),
                       (self.b_next, "Next (→)"), (self.b_last, "Last (End)")):
            b.setToolTip(tip); b.setFixedWidth(40)
            bar.addWidget(b)
        self.pos_label = QLabel("No image")
        bar.addWidget(self.pos_label, 1)
        self.zoom_label = QLabel("100%")
        for text, fn, tip in (("−", lambda: self.view.zoom(1 / 1.25), "Zoom out (-)"),
                              ("+", lambda: self.view.zoom(1.25), "Zoom in (+)"),
                              ("Fit", lambda: self.view.fit(), "Fit image (F)"),
                              ("100%", lambda: self.view.reset_zoom(), "Reset zoom (0)")):
            b = QPushButton(text); b.setToolTip(tip); b.clicked.connect(fn)
            b.setMinimumWidth(40)
            bar.addWidget(b)
        bar.addWidget(self.zoom_label)
        left.addLayout(bar)
        self.banner = QLabel("")
        left.addWidget(self.banner)
        self.view = CanvasView()
        self.view.selection_changed.connect(self._on_canvas_select)
        self.view.drag_started.connect(self._drag_started)
        self.view.drag_finished.connect(self._drag_finished)
        self.view.zoom_changed.connect(lambda z: self.zoom_label.setText(f"{z * 100:.0f}%"))
        left.addWidget(self.view, 1)
        self.hint = QLabel("Wheel: zoom · Right-drag: pan · Click: select · Drag handles / selected box: edit")
        self.hint.setObjectName("muted")
        left.addWidget(self.hint)
        root.addLayout(left, 1)

        # ---- right: panel ----
        panel = QVBoxLayout()
        info = QGroupBox("Image")
        il = QVBoxLayout(info)
        self.name_label = QLabel("-"); self.name_label.setWordWrap(True)
        self.dim_label = QLabel("-")
        self.count_label = QLabel("-")
        for w in (self.name_label, self.dim_label, self.count_label):
            il.addWidget(w)
        panel.addWidget(info)

        disp = QGroupBox("Display")
        dl = QVBoxLayout(disp)
        self.chk = {}
        for key, text in (("show_boxes", "Bounding boxes"), ("show_labels", "Class labels"),
                          ("show_masks", "Segmentation masks"), ("show_outlines", "Polygon outlines")):
            c = QCheckBox(text); c.setChecked(True)
            c.toggled.connect(lambda v, k=key: (setattr(self.view, k, v), self.view.viewport().update()))
            dl.addWidget(c)
        panel.addWidget(disp)

        al = QGroupBox("Annotations")
        all_ = QVBoxLayout(al)
        self.ann_list = QListWidget()
        self.ann_list.setMaximumHeight(150)
        self.ann_list.currentRowChanged.connect(self._on_list_select)
        all_.addWidget(self.ann_list)
        panel.addWidget(al)

        sel = QGroupBox("Selected annotation")
        form = QFormLayout(sel)
        self.class_combo = QComboBox()
        self.class_combo.activated.connect(self._class_changed)
        form.addRow("Class", self.class_combo)
        self.spin = {}
        for k, label in (("xc", "x center"), ("yc", "y center"), ("w", "width"), ("h", "height")):
            s = QDoubleSpinBox(); s.setDecimals(6); s.setRange(-1.0, 2.0); s.setSingleStep(0.005)
            s.editingFinished.connect(self._spin_finished)
            self.spin[k] = s
            form.addRow(label, s)
        self.area_label = QLabel("-"); self.area_label.setWordWrap(True); self.area_label.setMinimumHeight(52)
        form.addRow("Area", self.area_label)
        self.sel_box = sel
        panel.addWidget(sel)

        row = QHBoxLayout()
        self.b_del = QPushButton("Delete"); self.b_del.setObjectName("danger"); self.b_del.setToolTip("Delete (Del)")
        self.b_undo = QPushButton("Undo"); self.b_redo = QPushButton("Redo")
        self.b_del.clicked.connect(self.delete_selected)
        self.b_undo.clicked.connect(self.undo)
        self.b_redo.clicked.connect(self.redo)
        for b in (self.b_del, self.b_undo, self.b_redo):
            row.addWidget(b)
        panel.addLayout(row)
        row2 = QHBoxLayout()
        self.b_save = QPushButton("Save"); self.b_save.setObjectName("primary")
        self.b_save.setToolTip("Save to the working copy (Ctrl+S). The original dataset is never modified.")
        self.b_revert = QPushButton("Revert")
        self.b_save.clicked.connect(self.save)
        self.b_revert.clicked.connect(self.revert)
        row2.addWidget(self.b_save); row2.addWidget(self.b_revert)
        panel.addLayout(row2)
        self.chk_exclude = QCheckBox("Exclude this image from export")
        self.chk_exclude.toggled.connect(self._exclude_toggled)
        panel.addWidget(self.chk_exclude)

        il2 = QGroupBox("Issues in this image")
        l2 = QVBoxLayout(il2)
        self.issue_list = QListWidget()
        self.issue_list.setMaximumHeight(150)
        self.issue_list.currentRowChanged.connect(self._on_issue_select)
        self.b_next_issue = QPushButton("Jump to next issue (N)")
        self.b_next_issue.clicked.connect(self.next_issue)
        l2.addWidget(self.issue_list); l2.addWidget(self.b_next_issue)
        panel.addWidget(il2)
        panel.addStretch(1)
        wrap = QWidget(); wrap.setLayout(panel); wrap.setFixedWidth(340)
        root.addWidget(wrap)

        # ---- keyboard ----
        def sc(keys, fn):
            for k in keys if isinstance(keys, (list, tuple)) else [keys]:
                s = QShortcut(QKeySequence(k), self)
                s.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
                s.activated.connect(fn)
        sc(["Left", "A"], lambda: self.goto(self.idx - 1))
        sc(["Right", "D"], lambda: self.goto(self.idx + 1))
        sc("Home", lambda: self.goto(0))
        sc("End", lambda: self.goto(len(self.seq) - 1))
        sc(["+", "="], lambda: self.view.zoom(1.25))
        sc("-", lambda: self.view.zoom(1 / 1.25))
        sc("F", self.view.fit)
        sc("0", self.view.reset_zoom)
        sc("Delete", self.delete_selected)
        sc("Ctrl+Z", self.undo)
        sc(["Ctrl+Y", "Ctrl+Shift+Z"], self.redo)
        sc("Ctrl+S", self.save)
        sc("N", self.next_issue)
        self._update_controls()

    # ================= data flow =================
    @property
    def ds(self):
        return self.ctx.dataset

    def set_dataset(self, ds) -> None:
        self.seq = [r for r in ds.records if r.image_path] if ds else []
        self.idx = -1
        self.editor = None
        self.view.set_image(QImage())
        self.view.anns = []
        if ds:
            self.goto(0, force=True)
        else:
            self._update_controls()

    def refresh(self) -> None:
        """Reload current image state after a scan (keeps position)."""
        if self.ds and self.editor and not self.editor.modified:
            self._load(self.idx)

    def set_sequence(self, records: List[ImageRecord], index: int) -> None:
        if not self.confirm_leave():
            return
        self.seq = [r for r in records if r.image_path]
        self.goto(min(max(index, 0), len(self.seq) - 1), force=True)

    def show_issue(self, issue) -> bool:
        """Open the image of an issue and highlight its annotation line."""
        if not self.confirm_leave():
            return False
        rec = next((r for r in self.ds.records if r.key == issue.image_path), None)
        if rec is None or rec.image_path is None:
            QMessageBox.information(self, "Annotation Viewer",
                                    "This issue is not tied to an image that can be displayed.")
            return False
        if rec not in self.seq:
            self.seq = [r for r in self.ds.records if r.image_path]
        self.goto(self.seq.index(rec), force=True)
        if issue.line_number is not None and self.editor:
            for i, a in enumerate(self.editor.anns):
                if a.line_number == issue.line_number:
                    self._select(i)
                    break
        return True

    def confirm_leave(self) -> bool:
        if self.editor and self.editor.modified:
            r = QMessageBox.question(
                self, "Unsaved changes",
                f"'{self.editor.record.name}' has unsaved annotation changes.\nSave them to the working copy?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel)
            if r == QMessageBox.StandardButton.Cancel:
                return False
            if r == QMessageBox.StandardButton.Save:
                self.save()
            else:
                self.editor.modified = False
        return True

    def goto(self, i: int, force: bool = False) -> None:
        if not self.seq or not (0 <= i < len(self.seq)):
            return
        if not force and i == self.idx:
            return
        if not force and not self.confirm_leave():
            return
        self._load(i)

    def _load(self, i: int) -> None:
        self.idx = i
        rec = self.seq[i]
        self.editor = AnnotationEditor(self.ds, rec)
        img = load_qimage(rec.image_path)
        self.view.names = self.ds.names
        self.view.set_image(img)
        if img.isNull():
            self.banner.setText("<span style='color:#e5534b'>✖ The image file cannot be loaded.</span>")
        self.view.sel = -1
        self._bad_cycle = -1
        self._after_edit(keep_sel=False)

    # ================= refresh UI =================
    def _compute_findings(self) -> None:
        ed = self.editor
        fmt = resolve_format(self.ds, self.ctx.settings)
        size = (self.view.W, self.view.H) if self.view.W else None
        self.findings = [validate_annotation(a, fmt, len(self.ds.names), self.ctx.settings, size)
                         for a in ed.anns]

    def _after_edit(self, keep_sel: bool = True) -> None:
        ed = self.editor
        if ed is None:
            return
        self._compute_findings()
        self.view.anns = ed.anns
        bad = {}
        for i, fl in enumerate(self.findings):
            sevs = [f[1] for f in fl if f[1] != Severity.INFO]
            if sevs:
                bad[i] = min(sevs, key=lambda s: s.rank)
        self.view.bad = bad
        if not keep_sel or self.view.sel >= len(ed.anns):
            self.view.sel = -1
        rec = ed.record
        n_err = sum(1 for fl in self.findings for f in fl if f[1] == Severity.ERROR)
        n_warn = sum(1 for fl in self.findings for f in fl if f[1] == Severity.WARNING)
        file_iss = [i for i in self.ds.record_issues(rec) if i.category == "file"
                    and i.severity != Severity.INFO]
        n_err += sum(i.severity == Severity.ERROR for i in file_iss)
        n_warn += sum(i.severity == Severity.WARNING for i in file_iss)
        if n_err:
            self.banner.setText(f"<span style='color:#e5534b'><b>✖ {n_err} error(s)</b></span>"
                                + (f" · <span style='color:#e0a030'>⚠ {n_warn} warning(s)</span>" if n_warn else ""))
        elif n_warn:
            self.banner.setText(f"<span style='color:#e0a030'><b>⚠ {n_warn} warning(s)</b></span>")
        else:
            self.banner.setText("<span style='color:#4caf6a'>✔ No issues</span>")
        mod = " ● modified" if ed.modified else ""
        corr = " (corrected copy)" if rec.key in self.ds.corrections else ""
        self.pos_label.setText(f"{self.idx + 1} / {len(self.seq)} — {rec.name}{mod}{corr}")
        self.name_label.setText(f"<b>{rec.name}</b><br><span style='color:gray'>{rec.split} · {rec.image_path.parent}</span>")
        self.dim_label.setText(f"Dimensions: {self.view.W} × {self.view.H} px" if self.view.W else "Dimensions: unknown")
        self.count_label.setText(f"Annotations: {len(ed.anns)}")
        # annotation list
        self.ann_list.blockSignals(True)
        self.ann_list.clear()
        for i, a in enumerate(ed.anns):
            nm = self.ds.names[a.class_id] if 0 <= a.class_id < len(self.ds.names) else f"class {a.class_id}"
            it = QListWidgetItem(f"#{i + 1}  {nm}  [{a.kind}]  line {a.line_number}")
            it.setForeground(class_color(a.class_id))
            if i in bad:
                it.setText(it.text() + ("  ✖" if bad[i] == Severity.ERROR else "  ⚠"))
            self.ann_list.addItem(it)
        self.ann_list.setCurrentRow(self.view.sel)
        self.ann_list.blockSignals(False)
        # issue list
        self.issue_list.blockSignals(True)
        self.issue_list.clear()
        for i, fl in enumerate(self.findings):
            for t, sev, desc in fl:
                it = QListWidgetItem(f"#{i + 1}: {desc}")
                it.setForeground(severity_color(sev.value)); it.setData(Qt.ItemDataRole.UserRole, i)
                it.setToolTip(t)
                self.issue_list.addItem(it)
        for iss in file_iss:
            it = QListWidgetItem(f"{iss.issue_type}: {iss.description}")
            it.setForeground(severity_color(iss.severity.value)); it.setData(Qt.ItemDataRole.UserRole, -1)
            self.issue_list.addItem(it)
        self.issue_list.blockSignals(False)
        self.chk_exclude.blockSignals(True)
        self.chk_exclude.setChecked(rec.key in self.ds.excluded)
        self.chk_exclude.blockSignals(False)
        self._fill_selected()
        self._update_controls()
        self.view.viewport().update()

    def _fill_selected(self) -> None:
        ed, i = self.editor, self.view.sel
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        ids = list(range(len(self.ds.names)))
        if ed:
            ids = sorted(set(ids) | {a.class_id for a in ed.anns if a.class_id >= 0})
        for c in ids:
            self.class_combo.addItem(f"{c}: {self.ds.names[c] if c < len(self.ds.names) else 'class_' + str(c)}", c)
        self.class_combo.blockSignals(False)
        ok = ed is not None and 0 <= i < len(ed.anns)
        self.sel_box.setEnabled(ok)
        if not ok:
            self.area_label.setText("-")
            for s in self.spin.values():
                s.blockSignals(True); s.setValue(0); s.blockSignals(False)
            return
        a = ed.anns[i]
        k = self.class_combo.findData(a.class_id)
        self.class_combo.setCurrentIndex(k)
        isbox = a.kind == "bbox" and a.finite
        for s in self.spin.values():
            s.setEnabled(isbox)
        for s, v in zip(self.spin.values(), a.coords if isbox else [0, 0, 0, 0]):
            s.blockSignals(True); s.setValue(v); s.blockSignals(False)
        W, H = self.view.W, self.view.H
        if a.kind == "bbox" and a.finite:
            self.area_label.setText(f"Box {a.area() * 100:.2f}% of image ({a.coords[2] * W:.0f}×{a.coords[3] * H:.0f} px)")
        elif a.kind == "polygon" and a.renderable:
            self.area_label.setText(f"Polygon, {len(a.coords) // 2} points: {a.area() * 100:.2f}% of image "
                                    f"({a.area() * W * H:.0f} px²). Drag vertex handles to correct.")
        else:
            self.area_label.setText(f"Invalid line: {a.parse_error or a.raw}")

    def _update_controls(self) -> None:
        has = bool(self.seq) and self.editor is not None
        for b in (self.b_first, self.b_prev, self.b_next, self.b_last):
            b.setEnabled(has)
        ed = self.editor
        self.b_save.setEnabled(bool(ed and ed.modified))
        self.b_undo.setEnabled(bool(ed and ed.can_undo))
        self.b_redo.setEnabled(bool(ed and ed.can_redo))
        self.b_del.setEnabled(bool(ed and 0 <= self.view.sel < len(ed.anns)))
        self.b_revert.setEnabled(bool(ed and (ed.modified or ed.record.key in self.ds.corrections)))
        self.chk_exclude.setEnabled(has)
        self.b_next_issue.setEnabled(has)

    # ================= selection =================
    def _select(self, i: int) -> None:
        self.view.sel = i
        self.ann_list.blockSignals(True); self.ann_list.setCurrentRow(i); self.ann_list.blockSignals(False)
        self._fill_selected(); self._update_controls()
        self.view.viewport().update()
        if 0 <= i < len(self.editor.anns) and self.editor.anns[i].renderable and self.view.pix:
            x0, y0, x1, y1 = self.editor.anns[i].bbox_xyxy()
            self.view.ensureVisible(QRectF(x0 * self.view.W, y0 * self.view.H,
                                           max((x1 - x0) * self.view.W, 1), max((y1 - y0) * self.view.H, 1)), 60, 60)

    def _on_canvas_select(self, i: int) -> None:
        self._select(i)

    def _on_list_select(self, row: int) -> None:
        self._select(row)

    def _on_issue_select(self, row: int) -> None:
        it = self.issue_list.item(row)
        if it is not None:
            i = it.data(Qt.ItemDataRole.UserRole)
            if i is not None and i >= 0:
                self._select(i)

    def next_issue(self) -> None:
        if not self.editor:
            return
        bad = sorted(self.view.bad)
        if not bad:
            return
        nxt = next((b for b in bad if b > self.view.sel), bad[0])
        self._select(nxt)

    # ================= editing =================
    def _drag_started(self) -> None:
        self.editor.push_undo()

    def _drag_finished(self, moved: bool) -> None:
        if not moved:
            self.editor.pop_undo()
            return
        self._after_edit()

    def _class_changed(self, _i: int) -> None:
        if not self.editor or self.view.sel < 0:
            return
        cid = self.class_combo.currentData()
        if cid is not None and cid != self.editor.anns[self.view.sel].class_id:
            self.editor.change_class(self.view.sel, int(cid))
            self._after_edit()

    def _spin_finished(self) -> None:
        ed, i = self.editor, self.view.sel
        if not ed or not (0 <= i < len(ed.anns)) or ed.anns[i].kind != "bbox":
            return
        vals = [self.spin[k].value() for k in ("xc", "yc", "w", "h")]
        if all(abs(a - b) < 1e-9 for a, b in zip(vals, ed.anns[i].coords)):
            return
        ed.set_bbox(i, *vals)
        self._after_edit()

    def delete_selected(self) -> None:
        ed, i = self.editor, self.view.sel
        if ed and 0 <= i < len(ed.anns):
            ed.delete(i)
            self.view.sel = -1
            self._after_edit(keep_sel=False)

    def undo(self) -> None:
        if self.editor and self.editor.undo():
            self.view.sel = -1
            self._after_edit(keep_sel=False)

    def redo(self) -> None:
        if self.editor and self.editor.redo():
            self.view.sel = -1
            self._after_edit(keep_sel=False)

    def save(self) -> None:
        ed = self.editor
        if not ed or not ed.modified:
            return
        try:
            ed.save(self.ctx.settings)
        except OSError as e:
            QMessageBox.critical(self, "Save failed", f"Could not write the corrected label:\n{e}")
            return
        self._after_edit()
        self.ctx.status(f"Saved corrections for {ed.record.name} to the working copy "
                        "(original dataset untouched).")
        self.changed.emit()

    def revert(self) -> None:
        ed = self.editor
        if not ed:
            return
        had_saved = ed.record.key in self.ds.corrections
        if had_saved and not ed.modified:
            if QMessageBox.question(self, "Revert", "Discard the saved correction for this image "
                                    "and restore the original annotations?") != QMessageBox.StandardButton.Yes:
                return
            ed.revert_to_original()
            new = ed.validate(self.ctx.settings)
            self.ds.replace_annotation_issues(ed.record, new)
            self.changed.emit()
        else:
            ed.anns = [a.copy() for a in self.ds.effective_annotations(ed.record)]
            ed._undo.clear(); ed._redo.clear(); ed.modified = False
        self.view.sel = -1
        self._after_edit(keep_sel=False)

    def _exclude_toggled(self, on: bool) -> None:
        if not self.editor:
            return
        k = self.editor.record.key
        (self.ds.excluded.add if on else self.ds.excluded.discard)(k)
        self.ctx.excluded_changed()
