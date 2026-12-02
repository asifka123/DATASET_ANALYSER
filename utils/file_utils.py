"""File helpers, cancellation primitives."""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Callable, Iterator, Optional

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
# extensions that look like images but are not supported -> reported
OTHER_IMAGE_LIKE = {".gif", ".heic", ".heif", ".svg", ".ico", ".jfif", ".avif", ".jp2", ".dng", ".raw"}
IGNORED_EXTS = {".txt", ".yaml", ".yml", ".json", ".cache", ".csv", ".md", ".xml", ".db"}

ProgressFn = Callable[[int, int, str], None]


class ScanCancelled(Exception):
    """Raised inside background tasks when the user cancels."""


class CancelFlag:
    def __init__(self) -> None:
        self._ev = threading.Event()

    def cancel(self) -> None:
        self._ev.set()

    def is_set(self) -> bool:
        return self._ev.is_set()

    def check(self) -> None:
        if self._ev.is_set():
            raise ScanCancelled()


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def iter_files(folder: Path) -> Iterator[Path]:
    """Recursively yield files, skipping hidden entries."""
    try:
        entries = sorted(folder.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return
    for p in entries:
        if p.name.startswith("."):
            continue
        if p.is_dir():
            yield from iter_files(p)
        elif p.is_file():
            yield p


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"
