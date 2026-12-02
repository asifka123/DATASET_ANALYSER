import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import Settings            # noqa: E402
from utils.sample_dataset import make_image     # noqa: E402


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture(autouse=True)
def _isolated_appdata(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path_factory.mktemp("appdata")))


def build(root: Path, files: dict, names=("a", "b"), yaml_text="auto", splits=("train",)):
    """files: {'train/img1': 'label text' | None (missing label)} -> images/labels created."""
    for key, label in files.items():
        split, stem = key.split("/")
        make_image(root / "images" / split / f"{stem}.jpg", seed=abs(hash(key)) % 10_000)
        if label is not None:
            lp = root / "labels" / split / f"{stem}.txt"
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text(label)
    if yaml_text == "auto":
        import yaml
        d = {"path": ".", "names": list(names)}
        for s in sorted({k.split("/")[0] for k in files}):
            d[s] = f"images/{s}"
        (root / "data.yaml").write_text(yaml.safe_dump(d))
    elif yaml_text:
        (root / "data.yaml").write_text(yaml_text)
    return root


@pytest.fixture
def make_ds(tmp_path, settings):
    from core.dataset_loader import load_dataset
    from core.file_scanner import scan_dataset

    def _make(files, scan=True, **kw):
        root = build(tmp_path / "ds", files, **kw)
        ds = load_dataset(root)
        if scan:
            scan_dataset(ds, settings)
        return ds
    return _make


def types(ds, name=None):
    return [i.issue_type for i in ds.issues if name is None or i.image_name == name]
