import shutil

from models.issue import IssueType as T, Severity
from tests.conftest import types


def test_missing_label_file(make_ds):
    ds = make_ds({"train/a": None, "train/b": "0 0.5 0.5 0.2 0.2\n"})
    assert T.MISSING_LABEL in types(ds, "a.jpg")
    assert T.MISSING_LABEL not in types(ds, "b.jpg")


def test_missing_image_file(make_ds):
    ds = make_ds({"train/a": "0 0.5 0.5 0.2 0.2\n"})
    (ds.root / "labels" / "train" / "ghost.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    from core.dataset_loader import load_dataset
    from core.file_scanner import scan_dataset
    from config.settings import Settings
    ds = load_dataset(ds.root)
    scan_dataset(ds, Settings())
    assert T.MISSING_IMAGE in types(ds, "ghost.txt")


def test_unreadable_image(make_ds):
    ds = make_ds({"train/a": "0 0.5 0.5 0.2 0.2\n"}, scan=False)
    (ds.root / "images" / "train" / "a.jpg").write_bytes(b"garbage")
    from core.file_scanner import scan_dataset
    from config.settings import Settings
    scan_dataset(ds, Settings())
    assert T.UNREADABLE_IMAGE in types(ds, "a.jpg")
    assert ds.records[0].unreadable


def test_unsupported_format_reported(make_ds):
    ds = make_ds({"train/a": "0 0.5 0.5 0.2 0.2\n"}, scan=False)
    (ds.root / "images" / "train" / "weird.gif").write_bytes(b"GIF89a")
    from core.dataset_loader import load_dataset
    from core.file_scanner import scan_dataset
    from config.settings import Settings
    ds = load_dataset(ds.root)
    scan_dataset(ds, Settings())
    assert T.UNSUPPORTED_FORMAT in types(ds)


def test_duplicate_filenames_across_splits(make_ds):
    ds = make_ds({"train/same": "0 0.5 0.5 0.2 0.2\n", "val/same": "0 0.5 0.5 0.2 0.2\n"})
    assert types(ds).count(T.DUPLICATE_FILENAME) == 2


def test_dataset_without_data_yaml(make_ds):
    ds = make_ds({"train/a": "0 0.5 0.5 0.2 0.2\n"}, yaml_text=None)
    assert ds.yaml_path is None and ds.names == []
    assert T.NO_DATA_YAML in types(ds)
    assert len(ds.records) == 1


def test_dataset_with_missing_validation_split(make_ds):
    ds = make_ds({"train/a": "0 0.5 0.5 0.2 0.2\n", "test/b": "0 0.5 0.5 0.2 0.2\n"})
    assert ds.splits == ["train", "test"]


def test_invalid_folder_raises(tmp_path):
    import pytest
    from core.dataset_loader import DatasetLoadError, load_dataset
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "notes.md").write_text("hi")
    with pytest.raises(DatasetLoadError):
        load_dataset(tmp_path / "x")


def test_alternative_layouts(tmp_path):
    from core.dataset_loader import load_dataset
    from utils.sample_dataset import make_image
    root = tmp_path / "rf"
    for sp in ("train", "valid"):
        make_image(root / sp / "images" / "a.jpg", 1)
        (root / sp / "labels").mkdir(parents=True)
        (root / sp / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    ds = load_dataset(root)
    assert ds.splits == ["train", "val"] and all(r.label_exists for r in ds.records)
    flat = tmp_path / "flat"
    make_image(flat / "a.jpg", 2)
    (flat / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    ds2 = load_dataset(flat)
    assert ds2.records[0].label_exists


def test_manual_dataset_and_yaml_names(tmp_path):
    import yaml
    from core.dataset_loader import build_manual_dataset
    from tests.conftest import build
    root = build(tmp_path / "m", {"train/a": "0 0.5 0.5 0.2 0.2\n"}, yaml_text=None)
    ds = build_manual_dataset([("train", root / "images/train", root / "labels/train")], ["x", "y"])
    assert ds.names == ["x", "y"] and ds.records[0].label_exists
    from utils.yaml_utils import parse_names
    assert parse_names({"names": {0: "a", 2: "c"}}) == ["a", "class_1", "c"]


def test_cancel_scan(make_ds):
    import pytest
    from config.settings import Settings
    from core.file_scanner import scan_dataset
    from utils.file_utils import CancelFlag, ScanCancelled
    ds = make_ds({"train/a": "0 0.5 0.5 0.2 0.2\n"}, scan=False)
    flag = CancelFlag()
    flag.cancel()
    with pytest.raises(ScanCancelled):
        scan_dataset(ds, Settings(), cancel=flag)
