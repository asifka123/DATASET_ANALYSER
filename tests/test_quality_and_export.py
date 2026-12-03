"""Tests for image quality screening metrics and multi-format export."""
import json

import cv2
import numpy as np
from PIL import Image

from config.settings import Settings
from core.augmentor import AugSelection, AugmentationConfig, run_augmentation_batch
from core.dataset_loader import load_dataset
from core.export_manager import ExportOptions, plan_export, run_export
from core.file_scanner import scan_dataset
from core.image_preprocessor import apply_pipeline_batch
from core.pipeline_manager import PipelineOperation, ProcessingPipeline
from core.quality_inspector import inspect_image_quality
from models.dataset import ImageRecord
from models.issue import IssueType
from utils.sample_dataset import generate


def test_quality_inspector_detects_blur_dark_and_low_res(tmp_path):
    settings = Settings()

    # Dark, blurry, low-res image (32x32 uniform dark gray)
    p = tmp_path / "bad.png"
    Image.fromarray(np.full((32, 32, 3), 10, dtype=np.uint8)).save(p)
    rec = ImageRecord(stem="bad", split="train", image_path=p, label_path=None, width=32, height=32)
    m, issues = inspect_image_quality(rec, settings)
    types = {i.issue_type for i in issues}
    assert m["mean_brightness"] < 20
    assert IssueType.LOW_RESOLUTION in types
    assert IssueType.BLURRY_IMAGE in types
    assert IssueType.DARK_IMAGE in types

    # Sharp, well-exposed image
    p2 = tmp_path / "good.png"
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    for x in range(0, 256, 16):
        cv2.rectangle(arr, (x, 20), (x + 8, 236), (220, 220, 220), -1)
    Image.fromarray(arr).save(p2)
    rec2 = ImageRecord(stem="good", split="train", image_path=p2, label_path=None, width=256, height=256)
    _, issues2 = inspect_image_quality(rec2, settings)
    assert not issues2


def test_export_coco_classification_raw_and_preprocessed_augmented(tmp_path):
    root = generate(tmp_path / "ds")
    ds = load_dataset(root)
    scan_dataset(ds, Settings())

    # Preprocess + Augment
    recs = [r for r in ds.records if r.image_path]
    pipe = ProcessingPipeline([PipelineOperation("resize", True, {"preset": "224x224"})])
    apply_pipeline_batch(ds, recs, pipe)
    run_augmentation_batch(ds, AugmentationConfig(
        methods={"hflip": AugSelection(True, 1.0)}, copies_per_image=1, train_only=True
    ))

    # 1. COCO Detection
    coco_out = tmp_path / "out_coco"
    opts_coco = ExportOptions(
        output_dir=str(coco_out), exclude_errors=False,
        export_format="coco_detection", source_mode="preprocessed_augmented",
    )
    summary = run_export(ds, plan_export(ds, opts_coco), opts_coco)
    assert summary["validation_passed"]
    assert (coco_out / "annotations" / "instances_train.json").is_file()
    assert (coco_out / "processing_config.json").is_file()
    assert (coco_out / "augmentation_config.json").is_file()
    assert (coco_out / "quality_report.json").is_file()
    coco_data = json.loads((coco_out / "annotations" / "instances_train.json").read_text())
    assert len(coco_data["images"]) > 0 and len(coco_data["annotations"]) > 0

    # 2. Classification
    cls_out = tmp_path / "out_cls"
    opts_cls = ExportOptions(output_dir=str(cls_out), exclude_errors=False, export_format="classification")
    s_cls = run_export(ds, plan_export(ds, opts_cls), opts_cls)
    assert s_cls["images_exported"] > 0

    # 3. Raw
    raw_out = tmp_path / "out_raw"
    opts_raw = ExportOptions(output_dir=str(raw_out), exclude_errors=False, export_format="raw")
    s_raw = run_export(ds, plan_export(ds, opts_raw), opts_raw)
    assert s_raw["images_exported"] > 0

