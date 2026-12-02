from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView)

from core.issue_manager import summarize
from gui.styles import severity_color
from models.issue import Severity


class Card(QFrame):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        self.title = QLabel(title); self.title.setObjectName("cardTitle")
        self.value = QLabel("—"); self.value.setObjectName("cardValue")
        lay.addWidget(self.title); lay.addWidget(self.value)

    def set(self, text, color: str | None = None) -> None:
        self.value.setText(str(text))
        self.value.setStyleSheet(f"color:{color};" if color else "")


class Dashboard(QWidget):
    setup_requested = pyqtSignal()
    goto = pyqtSignal(int)

    def __init__(self, ctx) -> None:
        super().__init__()
        self.setObjectName("page")
        self.ctx = ctx
        outer = QVBoxLayout(self)
        title = QLabel("Dashboard"); title.setObjectName("h1")
        outer.addWidget(title)
        self.banner = QLabel("Select a dataset folder to begin.")
        self.banner.setWordWrap(True)
        outer.addWidget(self.banner)
        row = QHBoxLayout()
        self.cards = {k: Card(k) for k in ("Images", "Annotations", "Classes", "Errors", "Warnings", "Format")}
        for c in self.cards.values():
            row.addWidget(c)
        outer.addLayout(row)

        mid = QHBoxLayout()
        self.info = QTableWidget(0, 2)
        self.info.horizontalHeader().setVisible(False)
        self.info.verticalHeader().setVisible(False)
        self.info.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.info.setColumnWidth(0, 150)
        self.info.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.info.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.summary = QTableWidget(0, 3)
        self.summary.setHorizontalHeaderLabels(["Severity", "Issue type", "Count"])
        self.summary.verticalHeader().setVisible(False)
        self.summary.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.summary.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        left = QVBoxLayout(); left.addWidget(QLabel("Dataset information")); left.addWidget(self.info)
        right = QVBoxLayout(); right.addWidget(QLabel("Issue summary")); right.addWidget(self.summary)
        mid.addLayout(left, 1); mid.addLayout(right, 1)
        outer.addLayout(mid, 1)

        btns = QHBoxLayout()
        self.b_setup = QPushButton("Dataset setup / class names…")
        self.b_setup.clicked.connect(self.setup_requested)
        self.b_issues = QPushButton("View issues")
        self.b_issues.clicked.connect(lambda: self.goto.emit(3))
        self.b_explore = QPushButton("Browse images")
        self.b_explore.clicked.connect(lambda: self.goto.emit(1))
        for b in (self.b_setup, self.b_explore, self.b_issues):
            btns.addWidget(b)
        btns.addStretch(1)
        outer.addLayout(btns)
        self.refresh()

    def refresh(self) -> None:
        ds = self.ctx.dataset
        self.b_setup.setEnabled(ds is not None)
        self.b_issues.setEnabled(bool(ds and ds.scanned))
        self.b_explore.setEnabled(ds is not None)
        self.info.setRowCount(0)
        self.summary.setRowCount(0)
        if ds is None:
            for c in self.cards.values():
                c.set("—")
            self.banner.setText("Select a dataset folder to begin.")
            return
        imgs = [r for r in ds.records if r.image_path]
        c = ds.counts()
        if not ds.scanned:
            self.banner.setText("Dataset loaded. Press <b>Scan Dataset</b> to validate images and annotations.")
            for k in ("Annotations", "Errors", "Warnings", "Format"):
                self.cards[k].set("—")
            self.cards["Images"].set(len(imgs))
            self.cards["Classes"].set(len(ds.names))
        else:
            ne, nw = c[Severity.ERROR], c[Severity.WARNING]
            self.banner.setText("Scan finished: <b>no errors found.</b>" if ne == 0 else
                                f"Scan finished: <b>{ne} error(s)</b> need attention before training.")
            st = ds.stats or {}
            self.cards["Images"].set(st.get("total_images", len(imgs)))
            self.cards["Annotations"].set(st.get("total_annotations", "—"))
            self.cards["Classes"].set(st.get("num_classes", len(ds.names)))
            self.cards["Errors"].set(ne, "#e5534b" if ne else None)
            self.cards["Warnings"].set(nw, "#e0a030" if nw else None)
            self.cards["Format"].set(ds.fmt + (" (mixed)" if ds.fmt_mixed else ""))
        rows = [("Name", ds.name), ("Path", str(ds.root)),
                ("data.yaml", str(ds.yaml_path) if ds.yaml_path else "not found - use Dataset setup to enter class names"),
                ("Classes", ", ".join(ds.names) if ds.names else "(none defined)")]
        for sp in ds.splits:
            n = sum(1 for r in ds.records if r.split == sp and r.image_path)
            rows.append((f"Split '{sp}'", f"{n} images"))
        rows.append(("Corrected labels", str(len(ds.corrections))))
        for sev, desc in ds.structure_notes:
            rows.append((f"Note ({sev.value.lower()})", desc))
        self.info.setRowCount(len(rows))
        for i, (k, v) in enumerate(rows):
            self.info.setItem(i, 0, QTableWidgetItem(k))
            self.info.setItem(i, 1, QTableWidgetItem(v))
            self.info.item(i, 1).setToolTip(v)
        if ds.scanned:
            items = sorted(summarize(ds.issues).items(), key=lambda kv: (Severity(kv[0][0]).rank, -kv[1]))[:14]
            self.summary.setRowCount(len(items))
            for i, ((sev, typ), n) in enumerate(items):
                a = QTableWidgetItem(sev); a.setForeground(severity_color(sev))
                self.summary.setItem(i, 0, a)
                self.summary.setItem(i, 1, QTableWidgetItem(typ))
                self.summary.setItem(i, 2, QTableWidgetItem(str(n)))
