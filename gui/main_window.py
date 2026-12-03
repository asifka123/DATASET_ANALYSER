from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget,
                             QMainWindow, QMessageBox, QProgressBar, QPushButton, QSizePolicy,
                             QStackedWidget, QToolBar, QVBoxLayout, QWidget)

from config.settings import APP_NAME, APP_VERSION, Settings
from core.dataset_loader import DatasetLoadError, build_manual_dataset, import_dataset_zip, load_dataset
from core.duplicate_detector import find_near_duplicates
from core.file_scanner import scan_dataset
from core.statistics import compute_statistics
from gui.annotation_viewer import AnnotationViewer
from gui.augmentation_view import AugmentationView
from gui.dashboard import Dashboard
from gui.dataset_explorer import DatasetExplorer
from gui.edit_split_view import EditSplitView
from gui.export_view import ExportView
from gui.issue_manager_view import IssueManagerView
from gui.manual_dialog import ManualDatasetDialog
from gui.preprocessing_view import PreprocessingView
from gui.settings_dialog import SettingsDialog
from gui.statistics_view import StatisticsView
from gui.styles import apply_theme
from gui.workers import TaskWorker
from models.dataset import Dataset
from models.issue import IssueType, Issue, Severity

NAV = [
    "Dashboard", "Dataset Explorer", "Annotation Viewer", "Issues",
    "Statistics", "Edit Split", "Preprocessing", "Augmentation", "Export",
]


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.settings = settings
        self.dataset: Optional[Dataset] = None
        self.worker: Optional[TaskWorker] = None
        self.setWindowTitle(APP_NAME)
        self.resize(1360, 860)

        # ---- toolbar ----
        tb = QToolBar(); tb.setMovable(False)
        self.addToolBar(tb)
        self.b_select = QPushButton("Select Dataset"); self.b_select.setObjectName("primary")
        self.b_select.clicked.connect(self.select_dataset)
        self.b_import_zip = QPushButton("Import ZIP")
        self.b_import_zip.clicked.connect(self.select_dataset_zip)
        self.ds_label = QLabel("No dataset loaded")
        self.b_scan = QPushButton("Scan Dataset"); self.b_scan.setEnabled(False)
        self.b_scan.clicked.connect(self.scan)
        self.progress = QProgressBar(); self.progress.setFixedWidth(260); self.progress.setVisible(False)
        self.b_cancel = QPushButton("Cancel"); self.b_cancel.setVisible(False)
        self.b_cancel.clicked.connect(self.cancel_task)
        self.b_settings = QPushButton("Settings")
        self.b_settings.clicked.connect(self.open_settings)
        self.logo_label = QLabel()
        self.logo_label.setContentsMargins(10, 2, 8, 2)
        logo_path = Path(__file__).resolve().parent.parent / "assets" / "embsys_logo.png"
        if logo_path.is_file():
            pm = QPixmap(str(logo_path))
            if not pm.isNull():
                self.logo_label.setPixmap(pm.scaledToHeight(28, Qt.TransformationMode.SmoothTransformation))
        self.logo_label.setToolTip("Embsys Intelligence")
        spacer = QWidget(); spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        for w in (self.b_select, self.b_import_zip, self.ds_label, self.b_scan, self.progress, self.b_cancel,
                  spacer, self.b_settings, self.logo_label):
            tb.addWidget(w)

        # ---- sidebar ----
        side = QFrame(); side.setObjectName("sidebar"); side.setFixedWidth(220)
        sl = QVBoxLayout(side)
        brand = QLabel(f"<b>{APP_NAME}</b>"); brand.setWordWrap(True)
        brand.setContentsMargins(14, 14, 14, 8)
        sl.addWidget(brand)
        self.nav = QListWidget(); self.nav.setObjectName("nav")
        self.nav.addItems(NAV)
        sl.addWidget(self.nav, 1)
        self.side_name = QLabel("No dataset"); self.side_path = QLabel(""); self.side_path.setWordWrap(True)
        self.side_path.setObjectName("muted")
        self.side_name.setContentsMargins(14, 0, 14, 0); self.side_path.setContentsMargins(14, 0, 14, 0)
        ver = QLabel(f"Version {APP_VERSION}"); ver.setObjectName("muted"); ver.setContentsMargins(14, 0, 14, 10)
        for w in (self.side_name, self.side_path, ver):
            sl.addWidget(w)

        # ---- pages ----
        self.dashboard = Dashboard(self)
        self.explorer = DatasetExplorer(self)
        self.viewer = AnnotationViewer(self)
        self.issues = IssueManagerView(self)
        self.stats = StatisticsView(self)
        self.edit_split = EditSplitView(self)
        self.preprocessing = PreprocessingView(self)
        self.augmentation = AugmentationView(self)
        self.export = ExportView(self)
        self.stack = QStackedWidget()
        for p in (self.dashboard, self.explorer, self.viewer, self.issues, self.stats,
                  self.edit_split, self.preprocessing, self.augmentation, self.export):
            self.stack.addWidget(p)
        central = QWidget(); h = QHBoxLayout(central); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(0)
        h.addWidget(side)
        right = QVBoxLayout(); right.setContentsMargins(14, 10, 14, 6)
        right.addWidget(self.stack, 1)
        h.addLayout(right, 1)
        self.setCentralWidget(central)
        self.statusBar().showMessage("Ready")

        self.nav.setCurrentRow(0)
        self.nav.currentRowChanged.connect(self._nav_changed)
        self._nav_prev = 0
        self.dashboard.setup_requested.connect(self.dataset_setup)
        self.dashboard.goto.connect(self.nav.setCurrentRow)
        self.explorer.open_requested.connect(self._open_from_explorer)
        self.issues.open_issue.connect(self._open_issue)
        self.issues.open_path.connect(self._open_path)
        self.viewer.changed.connect(self._annotations_changed)

    # ================= context API for pages =================
    def status(self, msg: str) -> None:
        self.statusBar().showMessage(msg, 15000)

    def excluded_changed(self) -> None:
        self.export.refresh()
        self.explorer.apply_filters()
        self.issues.refresh_dups()

    def run_task(self, fn: Callable, label: str, on_ok: Callable, on_fail: Optional[Callable] = None) -> None:
        if self.worker is not None:
            QMessageBox.information(self, APP_NAME, "Another task is still running.")
            return
        w = TaskWorker(fn, self)
        self.worker = w
        self._busy(True, label)
        w.progress.connect(self._on_progress)

        def done(kind, payload=None):
            self.worker = None
            self._busy(False)
            w.deleteLater()
            if kind == "ok":
                on_ok(payload)
            elif kind == "fail":
                (on_fail or (lambda e: QMessageBox.critical(self, APP_NAME, f"{type(e).__name__}: {e}")))(payload)
            else:
                self.status(f"{label.rstrip('…')} cancelled.")
        w.succeeded.connect(lambda r: done("ok", r))
        w.failed.connect(lambda e: done("fail", e))
        w.cancelled.connect(lambda: done("cancel"))
        w.start()

    def cancel_task(self) -> None:
        if self.worker:
            self.worker.cancel()
            self.b_cancel.setEnabled(False)
            self.status("Cancelling…")

    def _busy(self, on: bool, label: str = "") -> None:
        self.progress.setVisible(on); self.b_cancel.setVisible(on); self.b_cancel.setEnabled(on)
        if on:
            self.progress.setRange(0, 0)
            self.statusBar().showMessage(label)
        self.b_select.setEnabled(not on)
        self.b_import_zip.setEnabled(not on)
        self.b_settings.setEnabled(not on)
        self.b_scan.setEnabled(not on and self.dataset is not None)
        self.nav.setEnabled(not on)

    def _on_progress(self, done: int, total: int, msg: str) -> None:
        if total > 0:
            self.progress.setRange(0, total); self.progress.setValue(min(done, total))
            self.progress.setFormat(f"%p%")
        self.statusBar().showMessage(msg)

    # ================= dataset loading =================
    def select_dataset(self) -> None:
        if not self.viewer.confirm_leave():
            return
        d = QFileDialog.getExistingDirectory(self, "Select YOLO dataset folder",
                                             self.settings.default_dataset_dir or "")
        if d:
            self.load_path(d)

    def select_dataset_zip(self) -> None:
        if not self.viewer.confirm_leave():
            return
        archive, _ = QFileDialog.getOpenFileName(
            self, "Import YOLO dataset ZIP", self.settings.default_dataset_dir or "",
            "ZIP archives (*.zip)")
        if archive:
            self.run_task(lambda p, c: import_dataset_zip(archive), "Importing ZIP dataset…", self._loaded,
                          lambda e: self._load_failed(e, archive))

    def load_path(self, path: str) -> None:
        loader = import_dataset_zip if Path(path).suffix.lower() == ".zip" else load_dataset
        self.run_task(lambda p, c: loader(path), "Loading dataset…", self._loaded,
                      lambda e: self._load_failed(e, path))

    def _load_failed(self, e: Exception, path: str) -> None:
        if isinstance(e, DatasetLoadError):
            box = QMessageBox(self)
            box.setWindowTitle("Not a valid dataset")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText(str(e))
            b = box.addButton("Select folders manually…", QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Close)
            box.exec()
            if box.clickedButton() is b:
                self.dataset_setup(initial_dir=path)
        else:
            QMessageBox.critical(self, "Could not load dataset", f"{type(e).__name__}: {e}")

    def _loaded(self, ds: Dataset) -> None:
        self._set_dataset(ds)
        msg = f"Loaded '{ds.name}': {len(ds.records)} entries."
        if ds.yaml_path is None:
            msg += " No data.yaml found - use 'Dataset setup' on the Dashboard to enter class names."
        if ds.corrections:
            msg += f" {len(ds.corrections)} saved correction(s) restored."
        self.status(msg)
        self.nav.setCurrentRow(0)

    def _set_dataset(self, ds: Dataset) -> None:
        self.dataset = ds
        self.ds_label.setText(f"  {ds.name}")
        self.side_name.setText(f"<b>{ds.name}</b>")
        self.side_path.setText(str(ds.root))
        self.side_path.setToolTip(str(ds.root))
        self.b_scan.setEnabled(True)
        self.refresh_all(reset_viewer=True)

    def dataset_setup(self, initial_dir: str = "") -> None:
        dlg = ManualDatasetDialog(self, self.dataset, initial_dir or self.settings.default_dataset_dir)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        pairs, names = dlg.result_data()
        self.run_task(lambda p, c: build_manual_dataset(pairs, names, self.dataset.name if self.dataset else "Manual dataset"),
                      "Loading folders…", self._loaded,
                      lambda e: QMessageBox.warning(self, "Dataset setup", str(e)))

    # ================= scanning =================
    def scan(self) -> None:
        ds = self.dataset
        if ds is None or not self.viewer.confirm_leave():
            return

        def job(progress, cancel):
            scan_dataset(ds, self.settings, progress, cancel)
            ds.stats = compute_statistics(ds)
            return ds

        self.run_task(job, "Scanning dataset…", self._scanned)

    def _scanned(self, ds: Dataset) -> None:
        c = ds.counts()
        self.status(f"Scan complete: {c[Severity.ERROR]} errors, {c[Severity.WARNING]} warnings, "
                    f"{c[Severity.INFO]} info.")
        self.refresh_all(reset_viewer=True)

    def run_near_duplicates(self) -> None:
        ds = self.dataset
        if not ds:
            return
        paths = [str(r.image_path) for r in ds.records if r.image_path and not r.unreadable]

        def job(progress, cancel):
            exact = [g for g in ds.duplicates if g.kind == "exact"]
            return find_near_duplicates(paths, self.settings.near_threshold, progress, cancel, exact)

        def done(groups):
            ds.duplicates = [g for g in ds.duplicates if g.kind == "exact"] + groups
            recs = {str(r.image_path): r for r in ds.records if r.image_path}
            ds.issues = [i for i in ds.issues if not (i.issue_type == IssueType.DUPLICATE_IMAGE and "Near" in i.description)]
            for gi, g in enumerate(ds.duplicates, 1):
                if g.kind != "near":
                    continue
                for p in g.paths:
                    r = recs.get(p)
                    if r:
                        ds.issues.append(Issue(r.name, r.key, str(r.label_path or ""), IssueType.DUPLICATE_IMAGE,
                                               Severity.WARNING, f"Near duplicate (group {gi}, {len(g.paths)} images)",
                                               split=r.split))
            self.issues.refresh(); self.dashboard.refresh()
            self.status(f"Near-duplicate detection finished: {len(groups)} group(s).")

        self.run_task(job, "Detecting near duplicates…", done)

    # ================= refresh / navigation =================
    def refresh_all(self, reset_viewer: bool = False) -> None:
        ds = self.dataset
        self.dashboard.refresh()
        self.explorer.set_dataset(ds)
        if reset_viewer:
            self.viewer.set_dataset(ds)
        else:
            self.viewer.refresh()
        self.issues.refresh()
        self.stats.refresh()
        self.edit_split.refresh()
        self.preprocessing.refresh()
        self.augmentation.refresh()
        self.export.refresh()

    def _annotations_changed(self) -> None:
        self.dashboard.refresh(); self.issues.refresh(); self.explorer.apply_filters(); self.export.refresh()

    def _nav_changed(self, row: int) -> None:
        if self._nav_prev == 2 and row != 2 and not self.viewer.confirm_leave():
            self.nav.blockSignals(True); self.nav.setCurrentRow(2); self.nav.blockSignals(False)
            return
        self._nav_prev = row
        self.stack.setCurrentIndex(row)

    def _open_from_explorer(self, records, index: int) -> None:
        self.viewer.set_sequence(records, index)
        self.nav.setCurrentRow(2)

    def _open_issue(self, issue) -> None:
        if self.viewer.show_issue(issue):
            self.nav.setCurrentRow(2)

    def _open_path(self, path: str) -> None:
        rec = next((r for r in self.dataset.records if r.image_path and str(r.image_path) == path), None)
        if rec:
            self.viewer.set_sequence([r for r in self.dataset.records if r.image_path],
                                     [r for r in self.dataset.records if r.image_path].index(rec))
            self.nav.setCurrentRow(2)

    def open_settings(self) -> None:
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec():
            apply_theme(QApplication.instance(), self.settings.theme)
            self.stats.refresh()
            self.status("Settings saved. Re-scan the dataset to apply validation changes.")

    def closeEvent(self, e) -> None:
        if not self.viewer.confirm_leave():
            e.ignore(); return
        if self.worker:
            self.worker.cancel(); self.worker.wait(3000)
        e.accept()
