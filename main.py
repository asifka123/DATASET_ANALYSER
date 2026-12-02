"""EMBSYS DATASET ANALYSER - entry point."""
import sys

from PyQt6.QtWidgets import QApplication

from config.settings import APP_NAME, Settings
from gui.main_window import MainWindow
from gui.styles import apply_theme


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    settings = Settings.load()
    apply_theme(app, settings.theme)
    win = MainWindow(settings)
    win.show()
    if len(sys.argv) > 1:                      # optional: python main.py path/to/dataset
        win.load_path(sys.argv[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
