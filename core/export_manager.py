"""Cleaned dataset export (never modifies the source dataset)."""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from config.settings import APP_NAME
from models.dataset import Dataset, ImageRecord
from models.issue import Severity
from utils.file_utils import CancelFlag, ProgressFn
from utils.label_utils import write_label_file
from utils.yaml_utils import write_yaml


@dataclass
class ExportOptions:
    output_dir: str = ""
    include_warnings: bool = True
    exclude_errors: bool = True
    exclude_duplicates: bool = False
    include_empty: bool = True


@dataclass
class PlanItem:
    record: ImageRecord
    include: bool
    reason: str = ""
    corrected: bool = False


@dataclass
class ExportPlan:
    items: List[PlanItem] = field(default_factory=list)

    @property
    def included(self) -> List[PlanItem]:
        return [i for i in self.items if i.include]

    @property
    def excluded(self) -> List[PlanItem]:
        return [i for i in self.items if not i.include]

    def summary(self) -> Dict[str, int]:
        reasons: Dict[str, int] = {}
        for i in self.excluded:
            reasons[i.reason] = reasons.get(i.reason, 0) + 1
        return reasons


def plan_export(dataset: Dataset, opts: ExportOptions) -> ExportPlan:
    by_key = dataset.issues_by_key()
    exact_drop = set()
    if opts.exclude_duplicates:
        for g in dataset.duplicates:
            if g.kind == "exact" and not any(p in dataset.duplicate_excluded for p in g.paths):
                exact_drop.update(sorted(g.paths)[1:])      # no choice made -> keep first
    plan = ExportPlan()
    for r in dataset.records:
        if r.image_path is None:
            plan.items.append(PlanItem(r, False, "label without image"))
            continue
        sevs = {i.severity for i in by_key.get(r.key, [])}
        anns = dataset.effective_annotations(r)
        corrected = r.key in dataset.corrections
        p = str(r.image_path)
        if r.key in dataset.excluded:
            item = PlanItem(r, False, "manually excluded")
        elif opts.exclude_duplicates and (p in dataset.duplicate_excluded or p in exact_drop):
            item = PlanItem(r, False, "duplicate image")
        elif r.unreadable:
            item = PlanItem(r, False, "unreadable image")
        elif opts.exclude_errors and Severity.ERROR in sevs:
            item = PlanItem(r, False, "has errors")
        elif not opts.include_warnings and Severity.WARNING in sevs:
            item = PlanItem(r, False, "has warnings")
        elif not anns and not opts.include_empty:
            item = PlanItem(r, False, "empty/background image")
        else:
            item = PlanItem(r, True, corrected=corrected)
        plan.items.append(item)
    return plan


def run_export(dataset: Dataset, plan: ExportPlan, opts: ExportOptions,
               progress: Optional[ProgressFn] = None, cancel: Optional[CancelFlag] = None) -> dict:
    cancel = cancel or CancelFlag()
    progress = progress or (lambda *_: None)
    out = Path(opts.output_dir)
    if not opts.output_dir:
        raise ValueError("No output folder selected")
    for s in dataset.sources:
        try:
            if out.resolve() == s.images_dir.resolve() or out.resolve() in s.images_dir.resolve().parents:
                raise ValueError("The output folder must not contain or equal the source dataset.")
        except OSError:
            pass
    if out.exists() and any(out.iterdir()):
        # never overwrite silently: refuse if it already holds dataset folders
        if (out / "images").exists() or (out / "labels").exists():
            raise ValueError("Output folder already contains images/ or labels/. Choose an empty folder.")
    out.mkdir(parents=True, exist_ok=True)
    items = plan.included
    n_corrected = n_bg = 0
    splits_used: Dict[str, str] = {}
    unsplit = {r.split for r in dataset.records} == {"all"}
    for i, it in enumerate(items):
        cancel.check()
        r = it.record
        if i % 10 == 0:
            progress(i, len(items), f"Exporting {r.name}")
        sub = "" if r.split == "all" else r.split
        rel = Path(r.rel or r.stem)
        img_dst = _unique(out / "images" / sub / rel.parent / r.image_path.name)
        lab_dst = out / "labels" / sub / img_dst.relative_to(out / "images" / sub).parent / (img_dst.stem + ".txt")
        img_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r.image_path, img_dst)
        splits_used[r.split] = f"images/{sub}".rstrip("/")
        if r.key in dataset.corrections:
            write_label_file(lab_dst, dataset.corrections[r.key])
            n_corrected += 1
        elif r.label_exists and r.label_path:
            lab_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(r.label_path, lab_dst)
        else:
            write_label_file(lab_dst, [])        # missing label exported as background
            n_bg += 1
    yaml_splits: Dict[str, str] = {}
    for sp in ("train", "val", "test"):
        if sp in splits_used:
            yaml_splits[sp] = splits_used[sp]
    if unsplit and "all" in splits_used:
        yaml_splits = {"train": "images", "val": "images"}
    write_yaml(out / "data.yaml", dataset.names, yaml_splits)
    summary = {
        "source": str(dataset.root),
        "output": str(out),
        "images_exported": len(items),
        "images_excluded": len(plan.excluded),
        "labels_corrected": n_corrected,
        "missing_labels_written_as_background": n_bg,
        "excluded_reasons": plan.summary(),
        "options": opts.__dict__,
    }
    (out / "export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [f"{APP_NAME} - export summary", "",
             f"Source: {summary['source']}", f"Output: {summary['output']}",
             f"Images exported: {summary['images_exported']}",
             f"Images excluded: {summary['images_excluded']}",
             f"Labels corrected: {n_corrected}", "Exclusion reasons:"]
    lines += [f"  - {k}: {v}" for k, v in plan.summary().items()] or ["  (none)"]
    (out / "export_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    progress(len(items), len(items), "Export complete")
    return summary


def _unique(p: Path) -> Path:
    if not p.exists():
        return p
    k = 1
    while True:
        c = p.with_name(f"{p.stem}_{k}{p.suffix}")
        if not c.exists():
            return c
        k += 1
