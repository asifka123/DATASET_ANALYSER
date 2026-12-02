from __future__ import annotations

from pathlib import Path
from typing import List

from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (QAbstractItemView, QButtonGroup, QComboBox, QFileDialog, QFrame, QHBoxLayout,
                             QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton, QRadioButton,
                             QScrollArea, QSplitter, QTableView, QTabWidget, QTreeWidget,
                             QTreeWidgetItem, QVBoxLayout, QWidget)

from core.duplicate_detector import keep_one
from core.issue_manager import export_csv, export_duplicates_csv, filter_issues
from gui.styles import severity_color
from models.issue import Issue
from utils.file_utils import human_size
from utils.image_utils import ThumbnailCache, image_size
from config.settings import app_data_dir

COLS = ["Severity", "Image", "Issue type", "Description", "Line", "Class ID"]
_thumbs = ThumbnailCache(app_data_dir() / "thumbs")


class IssueModel(QAbstractTableModel):
    def __init__(self) -> None:
        super().__init__()
        self.rows: List[Issue] = []

    def set_issues(self, rows: List[Issue]) -> None:
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(COLS)

    def headerData(self, s, o, role=Qt.ItemDataRole.DisplayRole):
        if o == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return COLS[s]

    def _val(self, i: Issue, c: int):
        return [i.severity.rank, i.image_name, i.issue_type, i.description,
                i.line_number if i.line_number is not None else -1,
                i.class_id if i.class_id is not None else -1][c]

    def data(self, idx, role=Qt.ItemDataRole.DisplayRole):
        if not idx.isValid():
            return None
        i = self.rows[idx.row()]
        c = idx.column()
        if role == Qt.ItemDataRole.DisplayRole:
            return [i.severity.value, i.image_name, i.issue_type, i.description,
                    "" if i.line_number is None else i.line_number,
                    "" if i.class_id is None else i.class_id][c]
        if role == Qt.ItemDataRole.ForegroundRole and c == 0:
            return severity_color(i.severity.value)
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{i.image_path or '(dataset-level)'}\n{i.description}"

    def sort(self, col: int, order=Qt.SortOrder.AscendingOrder) -> None:
        self.layoutAboutToBeChanged.emit()
        self.rows.sort(key=lambda i: self._val(i, col), reverse=order == Qt.SortOrder.DescendingOrder)
        self.layoutChanged.emit()


class IssueManagerView(QWidget):
    open_issue = pyqtSignal(object)
    open_path = pyqtSignal(str)

    def __init__(self, ctx) -> None:
        super().__init__()
        self.setObjectName("page")
        self.ctx = ctx
        lay = QVBoxLayout(self)
        t = QLabel("Issues"); t.setObjectName("h1")
        lay.addWidget(t)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        self.tabs.addTab(self._build_issues(), "Issues")
        self.tabs.addTab(self._build_dups(), "Duplicate images")

    # ---------------- issues tab ----------------
    def _build_issues(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w)
        bar = QHBoxLayout()
        self.f_sev = QComboBox(); self.f_sev.addItems(["All severities", "ERROR", "WARNING", "INFO"])
        self.f_type = QComboBox(); self.f_split = QComboBox(); self.f_class = QComboBox()
        self.f_text = QLineEdit(); self.f_text.setPlaceholderText("Search image or description…")
        self.count = QLabel(""); self.count.setObjectName("muted")
        self.b_csv = QPushButton("Export CSV…")
        self.b_csv.clicked.connect(self.export)
        for x in (self.f_sev, self.f_type, self.f_split, self.f_class):
            bar.addWidget(x)
        bar.addWidget(self.f_text, 1); bar.addWidget(self.count); bar.addWidget(self.b_csv)
        lay.addLayout(bar)
        self.model = IssueModel()
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        h.setStretchLastSection(False)
        for c, wd in enumerate((90, 220, 220, 480, 60, 70)):
            self.table.setColumnWidth(c, wd)
        h.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.doubleClicked.connect(self._dbl)
        lay.addWidget(self.table, 1)
        hint = QLabel("Double-click an issue to open the image in the Annotation Viewer.")
        hint.setObjectName("muted")
        lay.addWidget(hint)
        for x in (self.f_sev, self.f_type, self.f_split, self.f_class):
            x.currentIndexChanged.connect(self.apply)
        self.f_text.textChanged.connect(self.apply)
        return w

    def refresh(self) -> None:
        ds = self.ctx.dataset
        for cb in (self.f_type, self.f_split, self.f_class):
            cb.blockSignals(True); cb.clear()
        self.f_type.addItem("All issue types", "")
        self.f_split.addItem("All splits", "")
        self.f_class.addItem("Any class", -1)
        if ds:
            for t in sorted({i.issue_type for i in ds.issues}):
                self.f_type.addItem(t, t)
            for s in ds.splits:
                self.f_split.addItem(s, s)
            for c in sorted({i.class_id for i in ds.issues if i.class_id is not None}):
                self.f_class.addItem(f"{c}: {ds.names[c]}" if c < len(ds.names) else str(c), c)
        for cb in (self.f_type, self.f_split, self.f_class):
            cb.blockSignals(False)
        self.apply()
        self.refresh_dups()

    def apply(self) -> None:
        ds = self.ctx.dataset
        if not ds:
            self.model.set_issues([]); self.count.setText(""); return
        sev = self.f_sev.currentText()
        c = self.f_class.currentData()
        rows = filter_issues(ds.issues, None if sev.startswith("All") else sev,
                             self.f_type.currentData() or None, self.f_split.currentData() or None,
                             None if c in (None, -1) else c, self.f_text.text())
        rows.sort(key=lambda i: (i.severity.rank, i.image_name, i.line_number or 0))
        self.model.set_issues(rows)
        self.count.setText(f"{len(rows)} of {len(ds.issues)}")

    def _dbl(self, idx) -> None:
        self.open_issue.emit(self.model.rows[idx.row()])

    def export(self) -> None:
        if not self.model.rows:
            QMessageBox.information(self, "Export CSV", "There are no issues to export.")
            return
        f, _ = QFileDialog.getSaveFileName(self, "Export issues", str(Path(self.ctx.settings.default_export_dir or ".") / "issues.csv"),
                                           "CSV (*.csv)")
        if f:
            try:
                n = export_csv(self.model.rows, f)
                self.ctx.status(f"Exported {n} issues to {f}")
            except OSError as e:
                QMessageBox.critical(self, "Export failed", str(e))

    # ---------------- duplicates tab ----------------
    def _build_dups(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w)
        bar = QHBoxLayout()
        self.dup_info = QLabel(""); self.dup_info.setObjectName("muted")
        self.b_near = QPushButton("Run near-duplicate detection")
        self.b_near.clicked.connect(lambda: self.ctx.run_near_duplicates())
        self.b_dup_csv = QPushButton("Export duplicates CSV…")
        self.b_dup_csv.clicked.connect(self.export_dups)
        bar.addWidget(self.dup_info, 1); bar.addWidget(self.b_near); bar.addWidget(self.b_dup_csv)
        lay.addLayout(bar)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.tree = QTreeWidget(); self.tree.setHeaderLabels(["Group", "Images"])
        self.tree.currentItemChanged.connect(self._group_selected)
        split.addWidget(self.tree)
        right = QWidget(); rl = QVBoxLayout(right)
        rl.addWidget(QLabel("Compare images in the selected group and choose which one to keep:"))
        self.cards_area = QScrollArea(); self.cards_area.setWidgetResizable(True)
        self.cards_host = QWidget(); self.cards_lay = QHBoxLayout(self.cards_host)
        self.cards_area.setWidget(self.cards_host)
        rl.addWidget(self.cards_area, 1)
        row = QHBoxLayout()
        self.b_keep = QPushButton("Keep selected, exclude the others from export")
        self.b_keep.setObjectName("primary")
        self.b_keep.clicked.connect(self._apply_keep)
        self.b_open = QPushButton("Open selected in viewer")
        self.b_open.clicked.connect(lambda: self._keep_path and self.open_path.emit(self._keep_path))
        row.addWidget(self.b_keep); row.addWidget(self.b_open)
        rl.addLayout(row)
        split.addWidget(right)
        split.setSizes([320, 700])
        lay.addWidget(split, 1)
        self._group = None
        self._keep_path = ""
        self.radios = QButtonGroup(self)
        return w

    def refresh_dups(self) -> None:
        ds = self.ctx.dataset
        self.tree.clear()
        self._clear_cards()
        if not ds:
            self.dup_info.setText(""); return
        ne = sum(g.kind == "exact" for g in ds.duplicates)
        nn = sum(g.kind == "near" for g in ds.duplicates)
        self.dup_info.setText(f"{ne} exact group(s), {nn} near-duplicate group(s). "
                              "Nothing is deleted automatically; chosen duplicates are only skipped on export."
                              if ds.scanned else "Run a scan to detect duplicates.")
        self.b_near.setEnabled(ds.scanned)
        for gi, g in enumerate(ds.duplicates, 1):
            it = QTreeWidgetItem([f"Group {gi} ({g.kind}" + (f", distance ≤ {g.distance})" if g.kind == "near" else ")"),
                                  str(len(g.paths))])
            it.setData(0, Qt.ItemDataRole.UserRole, gi - 1)
            self.tree.addTopLevelItem(it)
        self.tree.resizeColumnToContents(0)

    def _clear_cards(self) -> None:
        for b in list(self.radios.buttons()):
            self.radios.removeButton(b)
        while self.cards_lay.count():
            it = self.cards_lay.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self._group = None
        self._keep_path = ""

    def _group_selected(self, cur, _prev) -> None:
        self._clear_cards()
        ds = self.ctx.dataset
        if cur is None or ds is None:
            return
        g = ds.duplicates[cur.data(0, Qt.ItemDataRole.UserRole)]
        self._group = g
        kept = [p for p in g.paths if p not in ds.duplicate_excluded]
        self._keep_path = kept[0] if kept else g.paths[0]
        for p in g.paths:
            card = QFrame(); card.setObjectName("card"); cl = QVBoxLayout(card)
            pic = QLabel(); pic.setFixedSize(260, 220); pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
            data = _thumbs.get(Path(p), 260)
            if data:
                pm = QPixmap(); pm.loadFromData(data); pic.setPixmap(pm)
            sz = image_size(Path(p))
            try:
                fs = human_size(Path(p).stat().st_size)
            except OSError:
                fs = "?"
            cl.addWidget(pic)
            cl.addWidget(QLabel(f"<b>{Path(p).name}</b><br>{sz[0]}×{sz[1]} px · {fs}" if sz else Path(p).name))
            rb = QRadioButton("Keep this one"); rb.setChecked(p == self._keep_path)
            rb.toggled.connect(lambda on, path=p: on and setattr(self, "_keep_path", path))
            self.radios.addButton(rb)
            cl.addWidget(rb)
            pl = QLabel(str(Path(p).parent)); pl.setObjectName("muted"); pl.setWordWrap(True)
            cl.addWidget(pl)
            self.cards_lay.addWidget(card)
        self.cards_lay.addStretch(1)

    def _apply_keep(self) -> None:
        if self._group is None:
            return
        keep_one(self.ctx.dataset, self._group, self._keep_path)
        self.ctx.status(f"Keeping {Path(self._keep_path).name}; the other {len(self._group.paths) - 1} "
                        "image(s) will be skipped when 'Exclude duplicate images' is enabled on export.")
        self.ctx.excluded_changed()

    def export_dups(self) -> None:
        ds = self.ctx.dataset
        if not ds or not ds.duplicates:
            QMessageBox.information(self, "Export", "No duplicate groups to export."); return
        f, _ = QFileDialog.getSaveFileName(self, "Export duplicates", "duplicates.csv", "CSV (*.csv)")
        if f:
            n = export_duplicates_csv(ds.duplicates, f)
            self.ctx.status(f"Exported {n} duplicate entries to {f}")
