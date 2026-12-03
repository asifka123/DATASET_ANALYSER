"""Tests for preprocessing operations, pipeline undo/redo/JSON, and geometry sync."""
import numpy as np
from PIL import Image

from core.dataset_loader import load_dataset
from core.image_preprocessor import (
    OPERATION_SPECS,
    apply_operation,
    apply_pipeline_batch,
    apply_pipeline_to_array,
    default_parameters,
)
from core.pipeline_manager import PipelineOperation, ProcessingPipeline
from models.annotation import Annotation
from utils.sample_dataset import generate


def test_pipeline_undo_redo_move_and_json(tmp_path):
    pipe = ProcessingPipeline()
    pipe.add("resize", {"preset": "224x224"})
    pipe.add("clahe", {"clip_limit": 2.0, "tile_grid_size": 8})
    assert len(pipe.operations) == 2

    assert pipe.move(1, 0)
    assert pipe.operations[0].name == "clahe"
    assert pipe.undo()
    assert pipe.operations[0].name == "resize"
    assert pipe.redo()
    assert pipe.operations[0].name == "clahe"

    pipe.set_enabled(0, False)
    assert not pipe.operations[0].enabled

    cfg_path = tmp_path / "pipe.json"
    pipe.save_json(cfg_path)
    loaded = ProcessingPipeline.load_json(cfg_path)
    assert len(loaded.operations) == 2
    assert loaded.operations[0].name == "clahe"
    assert not loaded.operations[0].enabled


def test_all_preprocessing_operations_run():
    img = np.random.randint(20, 230, (96, 128, 3), dtype=np.uint8)
    anns = [
        Annotation(0, "bbox", [0.5, 0.5, 0.4, 0.4], 1),
        Annotation(1, "polygon", [0.2, 0.2, 0.8, 0.2, 0.8, 0.8, 0.2, 0.8], 2),
    ]
    for spec in OPERATION_SPECS:
        op = PipelineOperation(spec.name, True, default_parameters(spec.name))
        out_img, out_anns = apply_operation(img, anns, op)
        assert out_img.ndim == 3 and out_img.shape[2] == 3
        assert out_img.dtype == np.uint8
        assert len(out_anns) >= 1


def test_flip_h_updates_bbox_and_polygon():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    bbox = Annotation(0, "bbox", [0.25, 0.5, 0.2, 0.2], 1)
    poly = Annotation(1, "polygon", [0.1, 0.1, 0.3, 0.1, 0.3, 0.3, 0.1, 0.3], 2)
    out_img, out_anns = apply_operation(img, [bbox, poly], PipelineOperation("flip_h"))
    assert out_img.shape == (100, 100, 3)
    assert abs(out_anns[0].coords[0] - 0.75) < 1e-4
    assert abs(out_anns[1].coords[0] - 0.9) < 1e-4 or abs(max(out_anns[1].coords[0::2]) - 0.9) < 1e-4


def test_batch_preprocessing_non_destructive(tmp_path):
    root = generate(tmp_path / "ds")
    ds = load_dataset(root)
    recs = [r for r in ds.records if r.image_path][:3]
    orig_bytes = recs[0].image_path.read_bytes()

    pipe = ProcessingPipeline([
        PipelineOperation("resize", True, {"preset": "320x320", "maintain_aspect_ratio": True, "letterbox": True}),
        PipelineOperation("clahe", True, {"clip_limit": 2.0, "tile_grid_size": 8}),
    ])
    res = apply_pipeline_batch(ds, recs, pipe)
    assert res["succeeded"] == 3
    assert len(ds.processed) == 3
    # Original image must remain untouched
    assert recs[0].image_path.read_bytes() == orig_bytes
    pr = ds.processed[recs[0].key]
    assert pr.width == 320 and pr.height == 320
    with Image.open(pr.output_path) as im:
        assert im.size == (320, 320)

