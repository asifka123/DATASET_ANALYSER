"""Cleaned dataset export (YOLO, COCO, Classification, Raw) with validation. Never modifies source."""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config.settings import APP_NAME
from models.annotation import Annotation
from models.dataset import Dataset, ImageRecord
from models.issue import Severity
from utils.file_utils import CancelFlag, ProgressFn
from utils.label_utils import write_label_file
from utils.yaml_utils import write_yaml


EXPORT_FORMATS = (
    ("yolo_auto", "YOLO (Auto / Preserve Format)"),
    ("yolo_detection", "YOLO Detection"),
    ("yolo_segmentation", "YOLO Segmentation"),
    ("coco_detection", "COCO Detection"),
    ("coco_segmentation", "COCO Instance Segmentation"),
    ("classification", "Image Classification Folders"),
    ("raw", "Raw Images Only"),
)

EXPORT_SOURCES = (
    ("original", "Original Dataset"),
    ("preprocessed", "Preprocessed Dataset"),
    ("augmented", "Augmented Dataset Only"),
    ("preprocessed_augmented", "Preprocessed + Augmented Dataset"),
)


@dataclass
class ExportOptions:
    output_dir: str = ""
    include_warnings: bool = True
    exclude_errors: bool = True
    exclude_duplicates: bool = False
    include_empty: bool = True
    export_format: str = "yolo_auto"
    source_mode: str = "original"       # original | preprocessed | augmented | preprocessed_augmented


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
                exact_drop.update(sorted(g.paths)[1:])
    plan = ExportPlan()
    if opts.source_mode == "augmented":
        return plan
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


def _check_output_dir(dataset: Dataset, out_dir: str) -> Path:
    if not out_dir:
        raise ValueError("No output folder selected")
    out = Path(out_dir)
    for s in dataset.sources:
        try:
            if out.resolve() == s.images_dir.resolve() or out.resolve() in s.images_dir.resolve().parents:
                raise ValueError("The output folder must not contain or equal the source dataset.")
        except OSError:
            pass
    if out.exists() and any(out.iterdir()):
        if (out / "images").exists() or (out / "labels").exists() or (out / "annotations").exists():
            raise ValueError("Output folder already contains exported dataset folders. Choose an empty folder.")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _gather_entries(dataset: Dataset, plan: ExportPlan, opts: ExportOptions) -> List[Tuple[str, Path, List[Annotation], int, int, bool, Optional[Path]]]:
    """Return list of (split, image_path, annotations, width, height, is_corrected, orig_label_path)."""
    entries: List[Tuple[str, Path, List[Annotation], int, int, bool, Optional[Path]]] = []
    use_proc = opts.source_mode in ("preprocessed", "preprocessed_augmented")
    if opts.source_mode != "augmented":
        for it in plan.included:
            r = it.record
            if use_proc and r.key in dataset.processed:
                pr = dataset.processed[r.key]
                entries.append((r.split, pr.output_path, pr.annotations, pr.width, pr.height, True, None))
            else:
                anns = dataset.effective_annotations(r)
                w, h = r.width or 0, r.height or 0
                entries.append((r.split, r.image_path, anns, w, h, r.key in dataset.corrections,
                                r.label_path if r.label_exists else None))
    if opts.source_mode in ("augmented", "preprocessed_augmented"):
        for ar in dataset.augmented:
            entries.append((ar.split, ar.image_path, ar.annotations, ar.width, ar.height, True, None))
    return entries


def _convert_ann_for_yolo(ann: Annotation, target_fmt: str) -> Optional[Annotation]:
    if target_fmt == "yolo_detection" and ann.kind == "polygon" and len(ann.coords) >= 6:
        x0, y0, x1, y1 = ann.bbox_xyxy()
        out = ann.copy()
        out.kind = "bbox"
        out.coords = [(x0 + x1) / 2.0, (y0 + y1) / 2.0, max(1e-4, x1 - x0), max(1e-4, y1 - y0)]
        return out
    if target_fmt == "yolo_segmentation" and ann.kind == "bbox" and len(ann.coords) == 4:
        x0, y0, x1, y1 = ann.bbox_xyxy()
        out = ann.copy()
        out.kind = "polygon"
        out.coords = [x0, y0, x1, y0, x1, y1, x0, y1]
        return out
    return ann.copy()


def _ann_to_coco(ann: Annotation, ann_id: int, img_id: int, w: int, h: int, seg_mode: bool) -> Optional[dict]:
    if not ann.finite or w <= 0 or h <= 0:
        return None
    x0, y0, x1, y1 = ann.bbox_xyxy()
    bx, by = x0 * w, y0 * h
    bw, bh = max(0.0, (x1 - x0) * w), max(0.0, (y1 - y0) * h)
    if bw <= 0 or bh <= 0:
        return None
    item: dict = {
        "id": ann_id,
        "image_id": img_id,
        "category_id": max(0, int(ann.class_id)),
        "bbox": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
        "area": round(bw * bh, 2),
        "iscrowd": 0,
    }
    if seg_mode:
        if ann.kind == "polygon" and len(ann.coords) >= 6:
            pts = ann.points()
            poly = []
            for px, py in pts:
                poly.extend([round(px * w, 2), round(py * h, 2)])
            item["segmentation"] = [poly]
            item["area"] = round(ann.area() * w * h, 2)
        else:
            item["segmentation"] = [[
                round(bx, 2), round(by, 2),
                round(bx + bw, 2), round(by, 2),
                round(bx + bw, 2), round(by + bh, 2),
                round(bx, 2), round(by + bh, 2),
            ]]
    return item


def _validate_export(out: Path, fmt: str, expected_images: int) -> Tuple[bool, List[str]]:
    errs: List[str] = []
    if fmt.startswith("coco_"):
        ann_dir = out / "annotations"
        jsons = list(ann_dir.glob("*.json")) if ann_dir.is_dir() else []
        if not jsons:
            errs.append("Missing COCO annotation JSON files.")
        for jf in jsons:
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
                if "images" not in data or "annotations" not in data:
                    errs.append(f"Invalid COCO JSON structure in {jf.name}")
            except Exception as e:  # noqa: BLE001
                errs.append(f"Corrupt COCO JSON {jf.name}: {e}")
    elif fmt.startswith("yolo_"):
        if not (out / "data.yaml").is_file():
            errs.append("Missing data.yaml")
        imgs = [p for p in (out / "images").rglob("*") if p.is_file()] if (out / "images").is_dir() else []
        if len(imgs) != expected_images:
            errs.append(f"Expected {expected_images} images, found {len(imgs)}")
    return (len(errs) == 0), errs


def _write_sidecar_metadata(dataset: Dataset, out: Path, summary: dict) -> None:
    (out / "processing_config.json").write_text(
        json.dumps(dataset.pipeline_config or {"operations": []}, indent=2), encoding="utf-8"
    )
    (out / "augmentation_config.json").write_text(
        json.dumps(dataset.augmentation_config or {}, indent=2), encoding="utf-8"
    )
    if dataset.stats:
        safe_stats = {
            k: v for k, v in dataset.stats.items()
            if k != "class_df" and not hasattr(v, "to_dict")
        }
        (out / "dataset_stats.json").write_text(json.dumps(safe_stats, indent=2, default=str), encoding="utf-8")
    q_summary = {
        "counts": {s.value: c for s, c in dataset.counts().items()},
        "issues": [
            {"severity": i.severity.value, "type": i.issue_type, "image": i.image_name, "description": i.description}
            for i in dataset.issues[:1000]
        ],
    }
    (out / "quality_report.json").write_text(json.dumps(q_summary, indent=2), encoding="utf-8")
    (out / "export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        f"{APP_NAME} - export summary", "",
        f"Source: {summary['source']}",
        f"Output: {summary['output']}",
        f"Format: {summary['export_format']} (mode: {summary['source_mode']})",
        f"Images exported: {summary['images_exported']}",
        f"Images excluded: {summary['images_excluded']}",
        f"Validation passed: {summary['validation_passed']}",
    ]
    (out / "export_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def run_export(dataset: Dataset, plan: ExportPlan, opts: ExportOptions,
               progress: Optional[ProgressFn] = None, cancel: Optional[CancelFlag] = None) -> dict:
    cancel = cancel or CancelFlag()
    progress = progress or (lambda *_: None)
    out = _check_output_dir(dataset, opts.output_dir)

    entries = _gather_entries(dataset, plan, opts)
    fmt = opts.export_format
    n_corrected = n_bg = 0
    splits_used: Dict[str, str] = {}
    unsplit = {e[0] for e in entries} == {"all"}

    coco_buckets: Dict[str, dict] = {}
    coco_img_id = 1
    coco_ann_id = 1
    cats = [{"id": cid, "name": name} for cid, name in enumerate(dataset.names)]

    for i, (split, img_path, anns, w, h, is_corr, orig_lp) in enumerate(entries):
        cancel.check()
        if i % 10 == 0:
            progress(i, len(entries), f"Exporting {img_path.name}")
        sub = "" if split == "all" else split

        if fmt == "classification":
            cls_name = "unlabeled"
            if anns:
                cid = anns[0].class_id
                cls_name = dataset.names[cid] if 0 <= cid < len(dataset.names) else f"class_{cid}"
            img_dst = _unique(out / (sub or "all") / cls_name / img_path.name)
            img_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_path, img_dst)
            continue

        if fmt == "raw":
            img_dst = _unique(out / "images" / sub / img_path.name)
            img_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_path, img_dst)
            continue

        if fmt.startswith("coco_"):
            sp_key = sub or "all"
            img_dst = _unique(out / "images" / sp_key / img_path.name)
            img_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_path, img_dst)
            if sp_key not in coco_buckets:
                coco_buckets[sp_key] = {"images": [], "annotations": [], "categories": cats}
            if w <= 0 or h <= 0:
                from utils.image_utils import image_size
                sz = image_size(img_dst)
                w, h = sz if sz else (0, 0)
            coco_buckets[sp_key]["images"].append({
                "id": coco_img_id, "file_name": img_dst.name, "width": w, "height": h
            })
            seg_mode = (fmt == "coco_segmentation")
            for a in anns:
                ca = _ann_to_coco(a, coco_ann_id, coco_img_id, w, h, seg_mode)
                if ca is not None:
                    coco_buckets[sp_key]["annotations"].append(ca)
                    coco_ann_id += 1
            coco_img_id += 1
            continue

        # YOLO formats
        img_dst = _unique(out / "images" / sub / img_path.name)
        lab_dst = out / "labels" / sub / (img_dst.stem + ".txt")
        img_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, img_dst)
        splits_used[split] = f"images/{sub}".rstrip("/")

        if fmt in ("yolo_detection", "yolo_segmentation"):
            conv = [c for c in (_convert_ann_for_yolo(a, fmt) for a in anns) if c is not None]
            write_label_file(lab_dst, conv)
            n_corrected += 1
        elif is_corr:
            write_label_file(lab_dst, anns)
            n_corrected += 1
        elif orig_lp is not None:
            lab_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(orig_lp, lab_dst)
        else:
            write_label_file(lab_dst, [])
            n_bg += 1

    if fmt.startswith("coco_"):
        ann_dir = out / "annotations"
        ann_dir.mkdir(parents=True, exist_ok=True)
        for sp_key, payload in coco_buckets.items():
            (ann_dir / f"instances_{sp_key}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    elif fmt.startswith("yolo_"):
        yaml_splits: Dict[str, str] = {}
        for sp in ("train", "val", "test"):
            if sp in splits_used:
                yaml_splits[sp] = splits_used[sp]
        if unsplit and "all" in splits_used:
            yaml_splits = {"train": "images", "val": "images"}
        write_yaml(out / "data.yaml", dataset.names, yaml_splits)

    ok, val_errs = _validate_export(out, fmt, len(entries))
    summary = {
        "source": str(dataset.root),
        "output": str(out),
        "export_format": fmt,
        "source_mode": opts.source_mode,
        "images_exported": len(entries),
        "images_excluded": len(plan.excluded),
        "labels_corrected": n_corrected,
        "missing_labels_written_as_background": n_bg,
        "excluded_reasons": plan.summary(),
        "validation_passed": ok,
        "validation_errors": val_errs,
        "options": opts.__dict__,
    }
    _write_sidecar_metadata(dataset, out, summary)
    progress(len(entries), len(entries), "Export complete")
    return summary


def export_augmented_only(dataset: Dataset, out_dir: Path,
                          progress: Optional[ProgressFn] = None,
                          cancel: Optional[CancelFlag] = None) -> dict:
    """Convenience helper to export only generated augmented images in YOLO format."""
    opts = ExportOptions(output_dir=str(out_dir), export_format="yolo_auto", source_mode="augmented")
    return run_export(dataset, ExportPlan(), opts, progress, cancel)


def _unique(p: Path) -> Path:
    if not p.exists():
        return p
    k = 1
    while True:
        c = p.with_name(f"{p.stem}_{k}{p.suffix}")
        if not c.exists():
            return c
        k += 1
