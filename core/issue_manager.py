"""Issue filtering and CSV export."""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Optional

from models.issue import Issue, Severity


def filter_issues(issues: Iterable[Issue], severity: Optional[str] = None,
                  issue_type: Optional[str] = None, split: Optional[str] = None,
                  class_id: Optional[int] = None, text: str = "") -> List[Issue]:
    text = text.lower().strip()
    out = []
    for i in issues:
        if severity and i.severity.value != severity:
            continue
        if issue_type and i.issue_type != issue_type:
            continue
        if split and i.split != split:
            continue
        if class_id is not None and i.class_id != class_id:
            continue
        if text and text not in i.image_name.lower() and text not in i.description.lower():
            continue
        out.append(i)
    return out


def summarize(issues: Iterable[Issue]) -> Counter:
    return Counter((i.severity.value, i.issue_type) for i in issues)


CSV_HEADER = ["Issue ID", "Severity", "Image", "Image path", "Label path", "Split", "Issue type",
              "Description", "Line", "Class ID"]


def issue_row(i: Issue) -> list:
    return [i.issue_id, i.severity.value, i.image_name, i.image_path, i.label_path, i.split,
            i.issue_type, i.description, i.line_number if i.line_number is not None else "",
            i.class_id if i.class_id is not None else ""]


def export_csv(issues: Iterable[Issue], path: str | Path) -> int:
    n = 0
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for i in sorted(issues, key=lambda x: (x.severity.rank, x.image_name)):
            w.writerow(issue_row(i))
            n += 1
    return n


def export_duplicates_csv(groups, path: str | Path) -> int:
    n = 0
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Group", "Type", "Hamming distance", "Image path"])
        for gi, g in enumerate(groups, 1):
            for p in g.paths:
                w.writerow([gi, g.kind, g.distance if g.kind == "near" else "", p])
                n += 1
    return n
