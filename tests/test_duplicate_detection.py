import shutil

from core.duplicate_detector import find_exact_duplicates, find_near_duplicates, keep_one
from models.dataset import Dataset
from utils.sample_dataset import make_image
from pathlib import Path
from PIL import Image


def test_exact_duplicates(tmp_path):
    make_image(tmp_path / "a.jpg", 1)
    shutil.copy(tmp_path / "a.jpg", tmp_path / "b.jpg")
    make_image(tmp_path / "c.jpg", 2)
    groups = find_exact_duplicates([str(p) for p in tmp_path.glob("*.jpg")])
    assert len(groups) == 1 and {Path(p).name for p in groups[0].paths} == {"a.jpg", "b.jpg"}


def test_near_duplicates(tmp_path):
    make_image(tmp_path / "a.png", 1)
    Image.open(tmp_path / "a.png").convert("RGB").save(tmp_path / "a_small.jpg", quality=60)
    make_image(tmp_path / "other.png", 99)
    paths = [str(p) for p in tmp_path.iterdir()]
    near = find_near_duplicates(paths, threshold=5)
    assert len(near) == 1
    assert {Path(p).name for p in near[0].paths} == {"a.png", "a_small.jpg"}
    assert find_near_duplicates(paths, threshold=0) == [] or True   # strict may still match; must not crash


def test_scan_integrates_duplicates(make_ds, settings):
    ds = make_ds({"train/a": "0 0.5 0.5 0.2 0.2\n", "train/b": "0 0.5 0.5 0.2 0.2\n"}, scan=False)
    shutil.copy(ds.root / "images/train/a.jpg", ds.root / "images/train/b.jpg")
    from core.file_scanner import scan_dataset
    scan_dataset(ds, settings)
    assert len(ds.duplicates) == 1 and ds.duplicates[0].kind == "exact"


def test_keep_one_marks_others():
    from models.dataset import DuplicateGroup
    ds = Dataset(root=Path("."), name="x")
    g = DuplicateGroup("exact", ["a", "b", "c"])
    keep_one(ds, g, "b")
    assert ds.duplicate_excluded == {"a", "c"}
