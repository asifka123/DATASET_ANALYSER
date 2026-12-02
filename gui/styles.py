"""Application themes (Qt style sheets)."""
from __future__ import annotations

from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QApplication

PALETTES = {
    "dark": dict(bg="#1b1e23", panel="#23272e", card="#2a2f37", border="#363c46", text="#d7dae0",
                 muted="#8b93a1", accent="#4c9be8", accent_text="#ffffff", hover="#323843",
                 sidebar="#16181c", input="#1f2329"),
    "light": dict(bg="#f1f3f6", panel="#ffffff", card="#ffffff", border="#d5d9e0", text="#22262b",
                  muted="#6b7280", accent="#2f6fb5", accent_text="#ffffff", hover="#e6ebf2",
                  sidebar="#e4e8ee", input="#ffffff"),
}
SEVERITY_COLORS = {"ERROR": "#e5534b", "WARNING": "#e0a030", "INFO": "#4c9be8"}


def stylesheet(theme: str) -> str:
    p = PALETTES.get(theme, PALETTES["dark"])
    return f"""
* {{ font-family: "Segoe UI", "Inter", Arial, sans-serif; font-size: 13px; }}
QMainWindow, QDialog, QWidget#page {{ background: {p['bg']}; color: {p['text']}; }}
QWidget {{ color: {p['text']}; }}
QToolBar {{ background: {p['panel']}; border: none; border-bottom: 1px solid {p['border']}; padding: 6px; spacing: 8px; }}
QFrame#sidebar {{ background: {p['sidebar']}; border-right: 1px solid {p['border']}; }}
QListWidget#nav {{ background: transparent; border: none; outline: none; }}
QListWidget#nav::item {{ padding: 11px 14px; border-radius: 8px; margin: 2px 8px; }}
QListWidget#nav::item:selected {{ background: {p['accent']}; color: {p['accent_text']}; }}
QListWidget#nav::item:hover:!selected {{ background: {p['hover']}; }}
QFrame#card, QGroupBox {{ background: {p['card']}; border: 1px solid {p['border']}; border-radius: 10px; }}
QGroupBox {{ margin-top: 14px; padding: 12px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 4px; color: {p['muted']}; }}
QLabel#cardValue {{ font-size: 26px; font-weight: 600; }}
QLabel#cardTitle, QLabel#muted {{ color: {p['muted']}; }}
QLabel#h1 {{ font-size: 20px; font-weight: 600; }}
QPushButton {{ background: {p['card']}; border: 1px solid {p['border']}; border-radius: 7px; padding: 6px 14px; }}
QPushButton:hover {{ background: {p['hover']}; }}
QPushButton:disabled {{ color: {p['muted']}; background: {p['panel']}; }}
QPushButton#primary {{ background: {p['accent']}; color: {p['accent_text']}; border: none; font-weight: 600; }}
QPushButton#primary:disabled {{ background: {p['border']}; color: {p['muted']}; }}
QPushButton#danger {{ color: #e5534b; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
    background: {p['input']}; border: 1px solid {p['border']}; border-radius: 6px; padding: 4px 8px; }}
QComboBox QAbstractItemView {{ background: {p['panel']}; selection-background-color: {p['accent']}; }}
QTableView, QTableWidget, QTreeWidget, QListWidget {{ background: {p['panel']}; border: 1px solid {p['border']};
    border-radius: 8px; gridline-color: {p['border']}; alternate-background-color: {p['card']}; }}
QListWidget::item:selected, QTableView::item:selected, QTreeWidget::item:selected {{ background: {p['accent']}; color: {p['accent_text']}; }}
QHeaderView::section {{ background: {p['card']}; color: {p['muted']}; border: none; border-bottom: 1px solid {p['border']}; padding: 6px; }}
QProgressBar {{ background: {p['input']}; border: 1px solid {p['border']}; border-radius: 6px; text-align: center; height: 16px; }}
QProgressBar::chunk {{ background: {p['accent']}; border-radius: 5px; }}
QTabWidget::pane {{ border: 1px solid {p['border']}; border-radius: 8px; top: -1px; }}
QTabBar::tab {{ padding: 8px 16px; background: transparent; color: {p['muted']}; }}
QTabBar::tab:selected {{ color: {p['text']}; border-bottom: 2px solid {p['accent']}; }}
QScrollArea {{ border: none; background: transparent; }}
QToolTip {{ background: {p['panel']}; color: {p['text']}; border: 1px solid {p['border']}; }}
"""


def apply_theme(app: QApplication, theme: str) -> None:
    app.setStyle("Fusion")
    app.setStyleSheet(stylesheet(theme))


def severity_color(sev: str) -> QColor:
    return QColor(SEVERITY_COLORS.get(sev, "#888888"))


def class_color(cid: int) -> QColor:
    if cid < 0:
        return QColor("#9aa0a6")
    return QColor.fromHsvF((cid * 0.61803398875) % 1.0, 0.72, 0.96)
