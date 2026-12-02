"""Background task runner so the GUI thread never blocks."""
from __future__ import annotations

from typing import Callable

from PyQt6.QtCore import QThread, pyqtSignal

from utils.file_utils import CancelFlag, ScanCancelled


class TaskWorker(QThread):
    progress = pyqtSignal(int, int, str)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(object)         # the exception
    cancelled = pyqtSignal()

    def __init__(self, fn: Callable, parent=None) -> None:
        super().__init__(parent)
        self._fn = fn
        self.flag = CancelFlag()

    def cancel(self) -> None:
        self.flag.cancel()

    def run(self) -> None:
        try:
            result = self._fn(lambda d, t, m="": self.progress.emit(int(d), int(t), str(m)), self.flag)
        except ScanCancelled:
            self.cancelled.emit()
        except Exception as e:  # noqa: BLE001 - surfaced to the UI
            self.failed.emit(e)
        else:
            self.succeeded.emit(result)
