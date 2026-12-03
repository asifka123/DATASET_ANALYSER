"""Dataset scan: file integrity + annotation validation + optional duplicates."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import List, Optional

from config.settings import Settings
from core.annotation_validator import resolve_format, validate_record
from core.duplicate_detector import find_exact_duplicates, find_near_duplicates
from core.quality_inspector import inspect_image_quality
from models.dataset import Dataset, ImageRecord
from models.issue import Issue, IssueType as T, Severity
from utils.file_utils import CancelFlag, ProgressFn
from utils.image_utils import probe_image
from utils.label_utils import count_formats, detect_format, read_label_file

SEV = {"error": Severity.ERROR, "warning": Severity.WARNING}


def _issue(rec: Optional[ImageRecord], t: str, sev: Severity, desc: str, **kw) -> Issue:
    if rec is None:
        return Issue("(dataset)", "", "", t, sev, desc, **kw)
    return Issue(rec.name, rec.key, str(rec.label_path or ""), t, sev, desc, split=rec.split, **kw)


def scan_dataset(dataset: Dataset, settings: Settings, progress: Optional[ProgressFn] = None,
                 cancel: Optional[CancelFlag] = None) -> List[Issue]:
    """Run the full scan; fills dataset.issues / record data / format and returns issues."""
    cancel = cancel or CancelFlag()
    progress = progress or (lambda *_: None)
    issues: List[Issue] = []
    recs = dataset.records
    total = len(recs)
    det_total = poly_total = 0

    # ---- pass 1: images + label parsing ----
    for i, rec in enumerate(recs):
        cancel.check()
        if i % 25 == 0:
            progress(i, total, f"Reading {rec.name}")
        if rec.image_path:
            w, h, err = probe_image(rec.image_path)
            rec.width, rec.height, rec.unreadable = w, h, err is not None
            if err:
                issues.append(_issue(rec, T.UNREADABLE_IMAGE, Severity.ERROR, f"Image cannot be read ({err})"))
            elif settings.enable_quality_checks:
                qm, q_issues = inspect_image_quality(rec, settings)
                if qm:
                    dataset.quality_metrics[rec.key] = qm
                issues.extend(q_issues)
        else:
            issues.append(_issue(rec, T.MISSING_IMAGE, Severity.ERROR,
                                 "Label file has no matching image"))
        rec.annotations = []
        if rec.label_exists and rec.label_path:
            try:
                rec.annotations = read_label_file(rec.label_path)
            except OSError as e:
                issues.append(_issue(rec, T.MISSING_LABEL, Severity.ERROR, f"Label file unreadable: {e}"))
            d, p = count_formats(dataset.effective_annotations(rec))
            det_total += d
            poly_total += p
        elif rec.image_path:
            sev = SEV.get(settings.missing_label_severity, Severity.ERROR)
            issues.append(_issue(rec, T.MISSING_LABEL, sev, "No label file for this image"))

    # ---- format detection ----
    fmt, mixed = detect_format(det_total, poly_total)
    dataset.fmt, dataset.fmt_mixed = fmt, mixed
    use_fmt = resolve_format(dataset, settings)
    if mixed:
        issues.append(_issue(None, T.MIXED_FORMAT, Severity.WARNING,
                             f"Mixed annotation formats: {det_total} detection-style and "
                             f"{poly_total} polygon-style lines. Validating as '{use_fmt}'."))

    # ---- pass 2: annotation validation ----
    empty_sev = settings.empty_label_severity
    for i, rec in enumerate(recs):
        cancel.check()
        if i % 100 == 0:
            progress(i, total, f"Validating {rec.name}")
        anns = dataset.effective_annotations(rec)
        if rec.label_exists and not anns and rec.label_path:
            if empty_sev in SEV:
                issues.append(_issue(rec, T.EMPTY_LABEL, SEV[empty_sev],
                                     "Label file is empty (background image?)"))
        issues.extend(validate_record(rec, anns, dataset, settings))
        if mixed:
            d, p = count_formats(anns)
            if d and p:
                issues.append(_issue(rec, T.MIXED_FORMAT, Severity.WARNING,
                                     f"File mixes {d} detection and {p} polygon lines"))

    # ---- dataset-level checks ----
    by_name = defaultdict(list)
    by_split_stem = defaultdict(list)
    for r in recs:
        if r.image_path:
            by_name[r.image_path.name.lower()].append(r)
            by_split_stem[(r.split, r.rel)].append(r)
    for group in list(by_name.values()) + [g for g in by_split_stem.values()]:
        if len(group) > 1:
            names = ", ".join(sorted({r.split for r in group}))
            for r in group:
                issues.append(_issue(r, T.DUPLICATE_FILENAME, Severity.WARNING,
                                     f"Filename used {len(group)} times (splits: {names})"))
    # de-duplicate identical findings produced by both groupings
    seen, uniq = set(), []
    for i in issues:
        k = (i.image_path, i.issue_type, i.description, i.line_number)
        if k not in seen:
            seen.add(k)
            uniq.append(i)
    issues = uniq

    for path, split in dataset.unsupported_files:
        issues.append(Issue(path.name, str(path), "", T.UNSUPPORTED_FORMAT, Severity.WARNING,
                            f"Unsupported file type '{path.suffix}' in images folder", split=split))
    for sev, desc in dataset.structure_notes:
        issues.append(_issue(None, T.INVALID_STRUCTURE, sev, desc))
    if dataset.yaml_path is None:
        issues.append(_issue(None, T.NO_DATA_YAML, Severity.INFO,
                             "No data.yaml found; class names unavailable unless entered manually"))
    if not dataset.names:
        issues.append(_issue(None, T.NO_CLASS_NAMES, Severity.INFO,
                             "No class names defined; class range checks are disabled"))
    else:
        used = Counter(a.class_id for r in recs for a in dataset.effective_annotations(r))
        for cid, name in enumerate(dataset.names):
            if used.get(cid, 0) == 0:
                issues.append(_issue(None, T.UNUSED_CLASS, Severity.INFO,
                                     f"Class {cid} '{name}' has no annotations", class_id=cid))

    # ---- duplicates (optional / configurable) ----
    dataset.duplicates = []
    paths = [str(r.image_path) for r in recs if r.image_path and not r.unreadable]
    if settings.detect_exact_duplicates:
        progress(0, 1, "Looking for exact duplicates…")
        dataset.duplicates += find_exact_duplicates(paths, progress, cancel)
    if settings.detect_near_duplicates:
        progress(0, 1, "Looking for near duplicates…")
        dataset.duplicates += find_near_duplicates(
            paths, settings.near_threshold, progress, cancel,
            exclude_groups=[g for g in dataset.duplicates if g.kind == "exact"])
    rec_by_path = {str(r.image_path): r for r in recs if r.image_path}
    for gi, g in enumerate(dataset.duplicates, 1):
        for p in g.paths:
            r = rec_by_path.get(p)
            if r:
                issues.append(_issue(r, T.DUPLICATE_IMAGE, Severity.WARNING,
                                     f"{g.kind.capitalize()} duplicate (group {gi}, {len(g.paths)} images)"))

    dataset.issues = issues
    dataset.scanned = True
    progress(total, total, "Scan complete")
    return issues
