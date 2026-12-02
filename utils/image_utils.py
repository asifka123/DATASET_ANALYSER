"""Image helpers: size probing, integrity check, thumbnails with disk cache."""
from __future__ import annotations

import hashlib
import io
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # datasets may contain very large images


def probe_image(path: Path) -> Tuple[Optional[int], Optional[int], Optional[str]]:
    """Return (width, height, error). Does a header check plus Pillow verify()."""
    try:
        with Image.open(path) as im:
            w, h = im.size
            im.verify()
        if w <= 0 or h <= 0:
            return None, None, "Image has zero size"
        return w, h, None
    except Exception as e:  # noqa: BLE001 - any decoding failure means unreadable
        return None, None, f"{type(e).__name__}: {e}"


def image_size(path: Path) -> Optional[Tuple[int, int]]:
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:  # noqa: BLE001
        return None


class ThumbnailCache:
    """Small in-memory LRU + on-disk JPEG cache. Returns JPEG bytes."""

    def __init__(self, cache_dir: Optional[Path] = None, max_items: int = 2000) -> None:
        self.cache_dir = cache_dir
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_items = max_items
        self._mem: "OrderedDict[str, bytes]" = OrderedDict()

    def _key(self, path: Path, size: int) -> str:
        try:
            st = path.stat()
            sig = f"{path}|{st.st_mtime_ns}|{st.st_size}|{size}"
        except OSError:
            sig = f"{path}|{size}"
        return hashlib.sha1(sig.encode()).hexdigest()

    def get(self, path: Path, size: int = 160) -> Optional[bytes]:
        key = self._key(path, size)
        if key in self._mem:
            self._mem.move_to_end(key)
            return self._mem[key]
        disk = self.cache_dir / f"{key}.jpg" if self.cache_dir else None
        data: Optional[bytes] = None
        if disk and disk.exists():
            try:
                data = disk.read_bytes()
            except OSError:
                data = None
        if data is None:
            data = self._render(path, size)
            if data is None:
                return None
            if disk:
                try:
                    disk.write_bytes(data)
                except OSError:
                    pass
        self._mem[key] = data
        while len(self._mem) > self.max_items:
            self._mem.popitem(last=False)
        return data

    @staticmethod
    def _render(path: Path, size: int) -> Optional[bytes]:
        try:
            with Image.open(path) as im:
                im.draft("RGB", (size * 2, size * 2))
                im = im.convert("RGB")
                im.thumbnail((size, size))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=80)
                return buf.getvalue()
        except Exception:  # noqa: BLE001
            return None
