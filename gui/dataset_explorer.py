from __future__ import annotations

from typing import Dict, List, Optional

from PyQt6.QtCore import QObject, QPoint, QRunnable, QSize, Qt, QThreadPool, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QBrush, QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QLineEdit, QListView, QListWidget,
                             QListWidgetItem, QMenu, QVBoxLayout, QWidget, QAbstractItemView)

from config.settings import app_data_dir
from models.dataset import ImageRecord
from models.issue import IssueType, Severity
from utils.image_utils import ThumbnailCache

THUMB = 150
_cache = ThumbnailCache(app_data_dir() / "thumbs")


class _Sig(QObject):
    done = pyqtSignal(str, bytes)


class _ThumbTask(QRunnable):
    def __init__(self, key: str, path, sig: _Sig) -> None:
        super().__init__()
        self.key, self.path, self.sig = key, path, sig

    def run(self) -> None:
        data = _cache.get(self.path, THUMB)
        self.sig.done.emit(self.key, data or b"")


FILTERS = ["All images", "With errors", "With warnings", "Without annotations", "Missing labels",
           "Invalid annotations"]


class DatasetExplorer(QWidget):
    open_requested = pyqtSignal(list, int)      # sequence of records, index

    def __init__(self, ctx) -> None:
        super().__init__()
        self.setObjectName("page")
        self.ctx = ctx
        self.shown: List[ImageRecord] = []
        self.items: Dict[str, QListWidgetItem] = {}
        self._pending = set()
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(3)
        self.sig = _Sig()
        self.sig.done.connect(self._thumb_ready)
        lay = QVBoxLayout(self)
        t = QLabel("Dataset Explorer"); t.setObjectName("h1")
        lay.addWidget(t)
        bar = QHBoxLayout()
        self.f_kind = QComboBox(); self.f_kind.addItems(FILTERS)
        self.f_split = QComboBox()
        self.f_class = QComboBox()
        self.search = QLineEdit(); self.search.setPlaceholderText("Search filename…")
        self.count = QLabel(""); self.count.setObjectName("muted")
        for w in (self.f_kind, self.f_split, self.f_class):
            bar.addWidget(w)
        bar.addWidget(self.search, 1)
        bar.addWidget(self.count)
        lay.addLayout(bar)
        self.list = QListWidget()
        self.list.setViewMode(QListView.ViewMode.IconMode)
        self.list.setIconSize(QSize(THUMB, THUMB))
        self.list.setGridSize(QSize(THUMB + 26, THUMB + 56))
        self.list.setResizeMode(QListView.ResizeMode.Adjust)
        self.list.setMovement(QListView.Movement.Static)
        self.list.setUniformItemSizes(True)
        self.list.setWordWrap(True)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        self.list.itemActivated.connect(self._open)
        self.list.itemDoubleClicked.connect(self._open)
        lay.addWidget(self.list, 1)
        self.timer = QTimer(self); self.timer.setSingleShot(True); self.timer.setInterval(60)
        self.timer.timeout.connect(self._load_visible)
        self.list.verticalScrollBar().valueChanged.connect(lambda *_: self.timer.start())
        self._placeholder = QPixmap(THUMB, THUMB); self._placeholder.fill(QColor("#30353d"))
        self.f_kind.currentIndexChanged.connect(self.apply_filters)
        self.f_split.currentIndexChanged.connect(self.apply_filters)
        self.f_class.currentIndexChanged.connect(self.apply_filters)
        self.search.textChanged.connect(self.apply_filters)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.timer.start()

    def set_dataset(self, ds) -> None:
        for cb in (self.f_split, self.f_class):
            cb.blockSignals(True); cb.clear()
        self.f_split.addItem("All splits", "")
        if ds:
            for s in ds.splits:
                self.f_split.addItem(s, s)
            self.f_class.addItem("Any class", -1)
            n = len(ds.names) or (max([a.class_id for r in ds.records for a in r.annotations] + [-1]) + 1)
            for i in range(n):
                self.f_class.addItem(f"{i}: {ds.names[i] if i < len(ds.names) else 'class_' + str(i)}", i)
        else:
            self.f_class.addItem("Any class", -1)
        for cb in (self.f_split, self.f_class):
            cb.blockSignals(False)
        self.apply_filters()

    refresh = set_dataset

    def apply_filters(self) -> None:
        ds = self.ctx.dataset
        self.list.clear(); self.items.clear(); self.shown = []
        if ds is None:
            self.count.setText("")
            return
        kind = self.f_kind.currentText()
        split = self.f_split.currentData() or ""
        cls = self.f_class.currentData()
        cls = -1 if cls is None else cls
        text = self.search.text().lower().strip()
        by_key = ds.issues_by_key()
        for r in ds.records:
            if r.image_path is None:
                continue
            if split and r.split != split:
                continue
            if text and text not in r.name.lower():
                continue
            iss = by_key.get(r.key, [])
            anns = ds.effective_annotations(r)
            if kind == "With errors" and not any(i.severity == Severity.ERROR for i in iss):
                continue
            if kind == "With warnings" and not any(i.severity == Severity.WARNING for i in iss):
                continue
            if kind == "Without annotations" and anns:
                continue
            if kind == "Missing labels" and r.label_exists:
                continue
            if kind == "Invalid annotations" and not any(
                    i.severity == Severity.ERROR and i.category == "annotation" for i in iss):
                continue
            if cls >= 0 and not any(a.class_id == cls for a in anns):
                continue
            self.shown.append(r)
            ne = sum(i.severity == Severity.ERROR for i in iss)
            nw = sum(i.severity == Severity.WARNING for i in iss)
            line2 = f"{len(anns)} ann"
            if ne: line2 += f"  ✖ {ne}"
            if nw: line2 += f"  ⚠ {nw}"
            it = QListWidgetItem(QIcon(self._placeholder), f"{r.name}\n{line2}")
            it.setData(Qt.ItemDataRole.UserRole, len(self.shown) - 1)
            it.setToolTip(str(r.image_path) + ("\nExcluded from export" if r.key in ds.excluded else ""))
            if ne:
                it.setForeground(QBrush(QColor("#e5534b")))
            elif nw:
                it.setForeground(QBrush(QColor("#e0a030")))
            if r.key in ds.excluded:
                it.setBackground(QBrush(QColor(128, 128, 128, 60)))
            self.list.addItem(it)
            self.items[r.key] = it
        self.count.setText(f"{len(self.shown)} images")
        self.timer.start()

    def _load_visible(self) -> None:
        if not self.shown:
            return
        vp = self.list.viewport().rect()
        first = self.list.indexAt(QPoint(5, 5)).row()
        first = max(0, first if first >= 0 else 0)
        n = self.list.count()
        for row in range(max(0, first - 8), min(n, first + 400)):
            it = self.list.item(row)
            if not self.list.visualItemRect(it).intersects(vp.adjusted(0, -THUMB, 0, THUMB)):
                if row > first:
                    break
                continue
            rec = self.shown[it.data(Qt.ItemDataRole.UserRole)]
            if it.data(Qt.ItemDataRole.DecorationRole) is not None and it.data(Qt.ItemDataRole.UserRole + 1):
                continue
            if rec.key in self._pending:
                continue
            self._pending.add(rec.key)
            self.pool.start(_ThumbTask(rec.key, rec.image_path, self.sig))

    def _thumb_ready(self, key: str, data: bytes) -> None:
        self._pending.discard(key)
        it = self.items.get(key)
        if it is None or not data:
            return
        pm = QPixmap()
        if pm.loadFromData(data):
            it.setIcon(QIcon(pm))
            it.setData(Qt.ItemDataRole.UserRole + 1, True)

    def _open(self, item: QListWidgetItem) -> None:
        self.open_requested.emit(list(self.shown), item.data(Qt.ItemDataRole.UserRole))

    def _menu(self, pos) -> None:
        sel = self.list.selectedItems()
        if not sel:
            return
        m = QMenu(self)
        a_open = m.addAction("Open in Annotation Viewer")
        a_ex = m.addAction(f"Exclude {len(sel)} image(s) from export")
        a_in = m.addAction(f"Include {len(sel)} image(s) in export")
        act = m.exec(self.list.mapToGlobal(pos))
        ds = self.ctx.dataset
        recs = [self.shown[i.data(Qt.ItemDataRole.UserRole)] for i in sel]
        if act == a_open:
            self._open(sel[0])
        elif act == a_ex:
            ds.excluded.update(r.key for r in recs)
            self.ctx.excluded_changed()
        elif act == a_in:
            ds.excluded.difference_update(r.key for r in recs)
            self.ctx.excluded_changed()
