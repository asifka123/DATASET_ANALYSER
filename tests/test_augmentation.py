"""Tests for Albumentations data augmentation with bbox & polygon synchronization."""
import numpy as np
from PIL import Image

from config.settings import Settings
from core.augmentor import AugSelection, AugmentationConfig, run_augmentation_batch
from core.dataset_loader import load_dataset
from core.file_scanner import scan_dataset
from utils.sample_dataset import generate


def test_augmentation_detection_train_only(tmp_path):
    root = generate(tmp_path / "ds_det")
    ds = load_dataset(root)
    scan_dataset(ds, Settings())
    cfg = AugmentationConfig(
        methods={
            "hflip": AugSelection(True, 1.0),
            "brightness": AugSelection(True, 0.8),
            "gauss_blur": AugSelection(True, 0.5),
            "cutout": AugSelection(True, 0.5),
        },
        intensity=0.5,
        copies_per_image=2,
        train_only=True,
        seed=42,
    )
    readable_train = sum(1 for r in ds.records if r.image_path and not r.unreadable and r.split == "train")
    res = run_augmentation_batch(ds, cfg)
    assert res["generated"] == readable_train * 2
    assert all(ar.split == "train" for ar in ds.augmented)
    assert all(ar.image_path.is_file() for ar in ds.augmented)


def test_augmentation_segmentation_preserves_polygons(tmp_path):
    root = tmp_path / "ds_seg"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    (root / "data.yaml").write_text("train: images/train\nval: images/train\nnames: ['obj']\n", encoding="utf-8")
    for idx in range(4):
        img = np.full((128, 128, 3), 80 + idx * 20, dtype=np.uint8)
        Image.fromarray(img).save(root / "images" / "train" / f"img_{idx}.png")
        (root / "labels" / "train" / f"img_{idx}.txt").write_text(
            "0 0.20 0.20 0.70 0.20 0.70 0.70 0.20 0.70\n", encoding="utf-8"
        )

    ds = load_dataset(root)
    cfg = AugmentationConfig(
        methods={
            "hflip": AugSelection(True, 1.0),
            "rotate": AugSelection(True, 1.0),
            "mosaic": AugSelection(True, 0.5),
        },
        intensity=0.4,
        copies_per_image=1,
        train_only=True,
        seed=7,
    )
    res = run_augmentation_batch(ds, cfg)
    assert res["generated"] == 4
    for ar in ds.augmented:
        for ann in ar.annotations:
            assert ann.kind == "polygon"
            assert len(ann.coords) >= 6 and len(ann.coords) % 2 == 0
            assert all(0.0 <= c <= 1.0 for c in ann.coords)
