"""Dataset discovery: locate data.yaml, image/label folders and match files."""
from __future__ import annotations

import json
import hashlib
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from config.settings import app_data_dir
from models.annotation import Annotation
from models.dataset import Dataset, ImageRecord, Source
from models.issue import Severity
from utils.file_utils import IGNORED_EXTS, IMAGE_EXTS, OTHER_IMAGE_LIKE, iter_files
from utils.label_utils import read_label_file, renumber
from utils.yaml_utils import find_yaml, parse_names, read_yaml, split_paths

SPLIT_ALIASES = {"train": "train", "training": "train", "val": "val", "valid": "val",
                 "validation": "val", "test": "test", "testing": "test"}


class DatasetLoadError(Exception):
    """Raised when the selected folder cannot be interpreted as a YOLO dataset."""


def _norm_split(name: str) -> Optional[str]:
    return SPLIT_ALIASES.get(name.lower())


def _labels_for(images_dir: Path) -> Optional[Path]:
    """Derive labels folder from an images folder (.../images/x -> .../labels/x)."""
    parts = list(images_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            cand = Path(*parts[:i], "labels", *parts[i + 1:])
            if cand.is_dir():
                return cand
            return cand  # expected location even if missing (reported later)
    sib = images_dir.parent / "labels"
    return sib if sib.is_dir() else None


def _has_images(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    return any(p.suffix.lower() in IMAGE_EXTS for p in iter_files(folder))


def _resolve_dir(value: str, bases: Iterable[Path]) -> Optional[Path]:
    v = Path(value)
    if v.is_absolute():
        return v if v.is_dir() else None
    for b in bases:
        c = (b / v).resolve()
        if c.is_dir():
            return c
    # Roboflow style "../train/images": strip leading ../ and retry from each base
    stripped = Path(*[p for p in v.parts if p not in ("..", ".")]) if v.parts else v
    for b in bases:
        c = (b / stripped).resolve()
        if c.is_dir():
            return c
    return None


def _sources_from_yaml(root: Path, yaml_path: Path, data: dict, notes: list) -> List[Source]:
    sources: List[Source] = []
    bases = []
    if data.get("path"):
        base = Path(str(data["path"]))
        bases.append(base if base.is_absolute() else (yaml_path.parent / base))
    bases += [yaml_path.parent, root]
    for split, values in split_paths(data).items():
        for v in values:
            if v.lower().endswith(".txt"):
                notes.append((Severity.WARNING,
                              f"'{split}' in data.yaml points to a text list ({v}); "
                              "image lists are not scanned - select folders manually."))
                continue
            d = _resolve_dir(v, bases)
            if d is None:
                notes.append((Severity.WARNING, f"'{split}' path from data.yaml not found: {v}"))
                continue
            sources.append(Source(split, d, _labels_for(d)))
    return sources


def _sources_from_structure(root: Path) -> List[Source]:
    found: List[Source] = []
    # A: root/images/<split>
    img_root = root / "images"
    if img_root.is_dir():
        any_split = False
        for sub in sorted(img_root.iterdir()):
            sp = _norm_split(sub.name) if sub.is_dir() else None
            if sp:
                any_split = True
                found.append(Source(sp, sub, root / "labels" / sub.name))
        if not any_split and _has_images(img_root):
            found.append(Source("all", img_root, root / "labels"))
    # B: root/<split>/images
    for sub in sorted(root.iterdir()) if root.is_dir() else []:
        sp = _norm_split(sub.name) if sub.is_dir() else None
        if sp and (sub / "images").is_dir() and not any(s.split == sp for s in found):
            found.append(Source(sp, sub / "images", sub / "labels"))
    # C: folder with images directly inside
    if not found and _has_images(root):
        lab = root.parent / "labels" if (root.parent / "labels").is_dir() else root
        if root.name.lower() == "images" and (root.parent / "labels").is_dir():
            lab = root.parent / "labels"
        found.append(Source("all", root, lab))
    return found


def _build_records(sources: List[Source], dataset: Dataset) -> None:
    seen_labels = set()
    for src in sources:
        lab_dir = src.labels_dir
        if lab_dir is None or not lab_dir.is_dir():
            dataset.structure_notes.append((
                Severity.WARNING, f"Labels folder for split '{src.split}' not found "
                                  f"(expected {lab_dir}); all its images count as unlabeled."))
        same_dir = lab_dir is not None and lab_dir == src.images_dir
        for f in iter_files(src.images_dir):
            ext = f.suffix.lower()
            if ext in IMAGE_EXTS:
                rel = f.relative_to(src.images_dir).with_suffix("")
                lp = (lab_dir / rel.parent / (f.stem + ".txt")) if lab_dir else None
                exists = bool(lp and lp.is_file())
                if exists:
                    seen_labels.add(lp)
                dataset.records.append(ImageRecord(
                    stem=f.stem, split=src.split, image_path=f, label_path=lp,
                    label_exists=exists, rel=rel.as_posix()))
            elif ext in OTHER_IMAGE_LIKE or (ext not in IGNORED_EXTS and ext):
                dataset.unsupported_files.append((f, src.split))
        if lab_dir is not None and lab_dir.is_dir() and not same_dir:
            for lf in iter_files(lab_dir):
                if lf.suffix.lower() == ".txt" and lf not in seen_labels:
                    rel = lf.relative_to(lab_dir).with_suffix("")
                    dataset.records.append(ImageRecord(
                        stem=lf.stem, split=src.split, image_path=None, label_path=lf,
                        label_exists=True, rel=rel.as_posix()))
        elif same_dir:
            for lf in iter_files(lab_dir):
                if (lf.suffix.lower() == ".txt" and lf not in seen_labels
                        and lf.name.lower() not in ("classes.txt", "labels.txt", "readme.txt")):
                    dataset.records.append(ImageRecord(
                        stem=lf.stem, split=src.split, image_path=None, label_path=lf,
                        label_exists=True, rel=lf.stem))


def load_dataset(root: str | Path) -> Dataset:
    """Load a YOLO dataset from a folder (with or without data.yaml)."""
    root = Path(root)
    if not root.is_dir():
        raise DatasetLoadError(f"'{root}' is not a folder.")
    ds = Dataset(root=root, name=root.name or str(root))
    ds.yaml_path = find_yaml(root)
    sources: List[Source] = []
    if ds.yaml_path:
        try:
            data = read_yaml(ds.yaml_path)
        except Exception as e:  # noqa: BLE001
            data = {}
            ds.structure_notes.append((Severity.WARNING, f"data.yaml could not be parsed: {e}"))
        ds.names = parse_names(data)
        sources = _sources_from_yaml(root, ds.yaml_path, data, ds.structure_notes)
    if not sources:
        sources = _sources_from_structure(root)
    if not sources:
        raise DatasetLoadError(
            "No image folders were found.\n\nExpected a layout like:\n"
            "  dataset/images/{train,val,test}  and  dataset/labels/{train,val,test}\n"
            "or  dataset/{train,val,test}/{images,labels}\n\n"
            "You can also choose the image and label folders manually.")
    ds.sources = _dedupe_sources(sources)
    _build_records(ds.sources, ds)
    if not ds.records:
        raise DatasetLoadError("The image folders were found but contain no supported images "
                               "or label files.")
    load_corrections(ds)
    return ds


def import_dataset_zip(archive: str | Path) -> Dataset:
    """Safely extract a ZIP dataset into app-managed storage and load it."""
    archive = Path(archive)
    if not archive.is_file() or archive.suffix.lower() != ".zip":
        raise DatasetLoadError(f"'{archive}' is not a ZIP file.")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()[:12]
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in archive.stem) or "dataset"
    destination = app_data_dir() / "imports" / f"{safe_name}_{digest}"
    if not destination.exists():
        destination.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(archive) as zf:
                base = destination.resolve()
                for item in zf.infolist():
                    # Reject absolute paths, parent traversal, and Windows drive paths.
                    member = Path(item.filename.replace("\\", "/"))
                    if member.is_absolute() or ".." in member.parts or (member.parts and ":" in member.parts[0]):
                        raise DatasetLoadError(f"Unsafe path in ZIP archive: {item.filename}")
                    target = (destination / Path(*member.parts)).resolve()
                    if target != base and base not in target.parents:
                        raise DatasetLoadError(f"Unsafe path in ZIP archive: {item.filename}")
                    if item.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(item) as source, target.open("wb") as output:
                            while chunk := source.read(1024 * 1024):
                                output.write(chunk)
        except (zipfile.BadZipFile, OSError) as exc:
            raise DatasetLoadError(f"Could not extract ZIP dataset: {exc}") from exc

    candidates = [destination, *(p for p in destination.rglob("*") if p.is_dir())]
    for candidate in candidates:
        try:
            return load_dataset(candidate)
        except DatasetLoadError:
            continue
    raise DatasetLoadError("The ZIP file was extracted, but no supported dataset layout was found.")


def build_manual_dataset(pairs: List[Tuple[str, Path, Optional[Path]]], names: List[str],
                         name: str = "Manual dataset") -> Dataset:
    """pairs = [(split, images_dir, labels_dir)]; used when data.yaml is missing/unusable."""
    srcs = []
    for split, img, lab in pairs:
        if img and Path(img).is_dir():
            srcs.append(Source(split or "all", Path(img), Path(lab) if lab else None))
    if not srcs:
        raise DatasetLoadError("Select at least one valid images folder.")
    root = srcs[0].images_dir.parent
    ds = Dataset(root=root, name=name, names=list(names), sources=srcs)
    _build_records(srcs, ds)
    if not ds.records:
        raise DatasetLoadError("The selected folders contain no supported images.")
    load_corrections(ds)
    return ds


def _dedupe_sources(sources: List[Source]) -> List[Source]:
    seen, out = set(), []
    for s in sources:
        k = (s.split, str(s.images_dir))
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


# ---- working-copy corrections (never touches the original dataset) ----
def working_dir(dataset: Dataset) -> Path:
    import hashlib
    h = hashlib.sha1(str(dataset.root).encode()).hexdigest()[:8]
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in dataset.name)
    return app_data_dir() / "working" / f"{safe}_{h}"


def load_corrections(dataset: Dataset) -> None:
    wd = working_dir(dataset)
    index = wd / "index.json"
    if not index.is_file():
        return
    try:
        mapping: Dict[str, str] = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    keys = {r.key for r in dataset.records}
    for key, rel in mapping.items():
        f = wd / rel
        if key in keys and f.is_file():
            anns = read_label_file(f)
            renumber(anns)
            dataset.corrections[key] = anns
