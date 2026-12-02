"""Parsing and writing YOLO label files."""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

from models.annotation import Annotation


def parse_line(line: str, line_number: int) -> Annotation | None:
    """Parse a single label line. Returns None for blank lines.

    Kind is inferred from token count: 4 coords -> bbox, anything else -> polygon.
    Non-numeric coordinates give kind="invalid" (raw line is preserved).
    """
    raw = line.strip()
    if not raw:
        return None
    tokens = raw.split()
    class_error = None
    try:
        class_id = int(tokens[0])
    except ValueError:
        class_id = -1
        try:
            float(tokens[0])
            class_error = f"Class ID '{tokens[0]}' is not an integer"
        except ValueError:
            class_error = f"Class ID '{tokens[0]}' is not a number"
    coords: List[float] = []
    for t in tokens[1:]:
        try:
            coords.append(float(t))
        except ValueError:
            return Annotation(class_id, "invalid", [], line_number, raw, class_error,
                              f"Non-numeric value '{t}'")
    kind = "bbox" if len(coords) == 4 else "polygon"
    return Annotation(class_id, kind, coords, line_number, raw, class_error)


def parse_label_text(text: str) -> List[Annotation]:
    out = []
    for i, line in enumerate(text.splitlines(), start=1):
        a = parse_line(line, i)
        if a is not None:
            out.append(a)
    return out


def read_label_file(path: Path) -> List[Annotation]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return parse_label_text(f.read())


def write_label_file(path: Path, anns: Sequence[Annotation]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(a.to_line() for a in anns)
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")


def renumber(anns: Sequence[Annotation]) -> None:
    for i, a in enumerate(anns, start=1):
        a.line_number = i


def count_formats(anns: Sequence[Annotation]) -> Tuple[int, int]:
    """Return (detection-looking lines, polygon-looking lines)."""
    det = sum(1 for a in anns if a.kind == "bbox")
    poly = sum(1 for a in anns if a.kind == "polygon" and len(a.coords) >= 6)
    return det, poly


def detect_format(det_lines: int, poly_lines: int) -> Tuple[str, bool]:
    """Return (format, mixed)."""
    if det_lines == 0 and poly_lines == 0:
        return "unknown", False
    mixed = det_lines > 0 and poly_lines > 0
    return ("detection" if det_lines >= poly_lines else "segmentation"), mixed
