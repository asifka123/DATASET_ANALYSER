from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PyQt6.QtWidgets import (QGridLayout, QHeaderView, QLabel, QScrollArea, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

from core.statistics import build_figures, stats_summary_rows


def _table(headers, rows) -> QTableWidget:
    t = QTableWidget(len(rows), len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            t.setItem(r, c, QTableWidgetItem(str(v)))
    t.setMinimumHeight(min(40 + 28 * max(len(rows), 1), 320))
    t.setMaximumHeight(320)
    return t


class StatisticsView(QWidget):
    def __init__(self, ctx) -> None:
        super().__init__()
        self.setObjectName("page")
        self.ctx = ctx
        outer = QVBoxLayout(self)
        t = QLabel("Statistics"); t.setObjectName("h1")
        outer.addWidget(t)
        self.area = QScrollArea(); self.area.setWidgetResizable(True)
        outer.addWidget(self.area, 1)
        self.refresh()

    def refresh(self) -> None:
        ds = self.ctx.dataset
        host = QWidget()
        lay = QVBoxLayout(host)
        st = ds.stats if ds else None
        if not st:
            lay.addWidget(QLabel("Scan a dataset to see statistics."))
            lay.addStretch(1)
            self.area.setWidget(host)
            return
        row = QGridLayout()
        row.addWidget(QLabel("Summary"), 0, 0)
        row.addWidget(_table(["Metric", "Value"], stats_summary_rows(st)), 1, 0)
        row.addWidget(QLabel("Images per split"), 0, 1)
        row.addWidget(_table(["Split", "Images"], list(st["per_split"].items())), 1, 1)
        lay.addLayout(row)
        lay.addWidget(QLabel("Classes"))
        df = st["class_df"]
        lay.addWidget(_table(["ID", "Class", "Annotations", "Images containing class"],
                             df[["class_id", "class_name", "annotations", "images"]].values.tolist()))
        ba, ma = st["bbox_areas"], st["mask_areas"]
        extra = []
        if ba:
            extra.append(f"Bounding boxes: {len(ba)}, median area {sorted(ba)[len(ba) // 2] * 100:.2f}% of image")
        if ma:
            extra.append(f"Segmentation masks: {len(ma)}, median area {sorted(ma)[len(ma) // 2] * 100:.2f}% of image")
        if extra:
            lay.addWidget(QLabel("<br>".join(extra)))
        figs = build_figures(st, dark=self.ctx.settings.theme == "dark")
        grid = QGridLayout()
        for i, (title, fig) in enumerate(figs.items()):
            canvas = FigureCanvasQTAgg(fig)
            canvas.setMinimumSize(420, 300)
            grid.addWidget(canvas, i // 2, i % 2)
        if not figs:
            lay.addWidget(QLabel("No chart data available for this dataset."))
        lay.addLayout(grid)
        lay.addStretch(1)
        self.area.setWidget(host)
