"""Dataset statistics and Matplotlib charts."""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

import pandas as pd
from matplotlib.figure import Figure

from models.dataset import Dataset
from models.issue import Severity


def compute_statistics(dataset: Dataset) -> dict:
    recs = [r for r in dataset.records if r.image_path]
    by_key = dataset.issues_by_key()
    per_split = Counter(r.split for r in recs)
    ann_per_class: Counter = Counter()
    img_per_class: Counter = Counter()
    sizes, res = [], Counter()
    obj_areas: List[float] = []
    box_areas: List[float] = []
    mask_areas: List[float] = []
    total_ann = empty = with_err = with_warn = 0
    for r in recs:
        anns = [a for a in dataset.effective_annotations(r) if a.kind != "invalid"]
        total_ann += len(anns)
        if not anns:
            empty += 1
        classes = set()
        for a in anns:
            if a.class_id >= 0:
                ann_per_class[a.class_id] += 1
                classes.add(a.class_id)
            if a.renderable:
                ar = a.area()
                if a.kind == "bbox":
                    box_areas.append(ar)
                else:
                    mask_areas.append(ar)
                obj_areas.append(ar)
        for c in classes:
            img_per_class[c] += 1
        if r.width and r.height:
            sizes.append((r.width, r.height))
            res[f"{r.width}x{r.height}"] += 1
        sevs = {i.severity for i in by_key.get(r.key, [])}
        with_err += Severity.ERROR in sevs
        with_warn += Severity.WARNING in sevs
    n_classes = len(dataset.names) or (max(ann_per_class) + 1 if ann_per_class else 0)
    names = dataset.names or [f"class_{i}" for i in range(n_classes)]
    class_df = pd.DataFrame({
        "class_id": range(n_classes),
        "class_name": [names[i] if i < len(names) else f"class_{i}" for i in range(n_classes)],
        "annotations": [ann_per_class.get(i, 0) for i in range(n_classes)],
        "images": [img_per_class.get(i, 0) for i in range(n_classes)],
    })
    return {
        "total_images": len(recs),
        "total_annotations": total_ann,
        "num_classes": n_classes,
        "per_split": dict(per_split),
        "class_df": class_df,
        "empty_images": empty,
        "images_with_errors": int(with_err),
        "images_with_warnings": int(with_warn),
        "avg_width": sum(s[0] for s in sizes) / len(sizes) if sizes else 0.0,
        "avg_height": sum(s[1] for s in sizes) / len(sizes) if sizes else 0.0,
        "resolutions": dict(res.most_common()),
        "bbox_areas": box_areas,
        "mask_areas": mask_areas,
        "object_areas": obj_areas,
        "format": dataset.fmt,
    }


def stats_summary_rows(stats: dict) -> List[tuple]:
    return [
        ("Total images", stats["total_images"]),
        ("Total annotations", stats["total_annotations"]),
        ("Classes", stats["num_classes"]),
        ("Empty images", stats["empty_images"]),
        ("Images with errors", stats["images_with_errors"]),
        ("Images with warnings", stats["images_with_warnings"]),
        ("Average width (px)", f"{stats['avg_width']:.0f}"),
        ("Average height (px)", f"{stats['avg_height']:.0f}"),
        ("Distinct resolutions", len(stats["resolutions"])),
    ]


def _style(fig: Figure, dark: bool):
    bg, fg = ("#23272e", "#d7dae0") if dark else ("#ffffff", "#222222")
    fig.patch.set_facecolor(bg)
    ax = fig.add_subplot(111)
    ax.set_facecolor(bg)
    for s in ax.spines.values():
        s.set_color(fg)
    ax.tick_params(colors=fg)
    ax.title.set_color(fg)
    ax.xaxis.label.set_color(fg)
    ax.yaxis.label.set_color(fg)
    return ax


def build_figures(stats: dict, dark: bool = True) -> Dict[str, Figure]:
    """Return {title: Figure}; charts without data are omitted."""
    figs: Dict[str, Figure] = {}
    accent = "#4c9be8"

    df = stats["class_df"]
    if len(df) and df["annotations"].sum() > 0:
        fig = Figure(figsize=(6, 3.6))
        ax = _style(fig, dark)
        d = df.head(40)
        ax.bar([str(n) for n in d["class_name"]], d["annotations"], color=accent)
        ax.set_title("Class distribution (annotations)")
        ax.set_ylabel("Annotations")
        ax.tick_params(axis="x", rotation=60 if len(d) > 6 else 0)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right" if len(d) > 6 else "center")
        fig.tight_layout()
        figs["Class distribution"] = fig

    sp = stats["per_split"]
    if sp and sum(sp.values()) > 0:
        fig = Figure(figsize=(6, 3.6))
        ax = _style(fig, dark)
        order = [s for s in ("train", "val", "test") if s in sp] + [s for s in sp if s not in ("train", "val", "test")]
        ax.bar(order, [sp[s] for s in order], color=["#4c9be8", "#e8a84c", "#5cc48a", "#a06be8"][:len(order)] or accent)
        ax.set_title("Images per split")
        ax.set_ylabel("Images")
        fig.tight_layout()
        figs["Split distribution"] = fig

    res = stats["resolutions"]
    if res:
        fig = Figure(figsize=(6, 3.6))
        ax = _style(fig, dark)
        items = list(res.items())[:12]
        ax.barh([k for k, _ in items][::-1], [v for _, v in items][::-1], color=accent)
        ax.set_title("Image resolution distribution" + (" (top 12)" if len(res) > 12 else ""))
        ax.set_xlabel("Images")
        fig.tight_layout()
        figs["Resolution distribution"] = fig

    areas = stats["object_areas"]
    if areas:
        fig = Figure(figsize=(6, 3.6))
        ax = _style(fig, dark)
        ax.hist([a * 100 for a in areas], bins=30, color=accent)
        ax.set_title("Object size distribution (% of image area)")
        ax.set_xlabel("Area (% of image)")
        ax.set_ylabel("Objects")
        fig.tight_layout()
        figs["Object size distribution"] = fig
    return figs
