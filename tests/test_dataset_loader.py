from core.annotation_editor import AnnotationEditor
from core.export_manager import ExportOptions, plan_export, run_export
from core.report_generator import generate_excel, generate_html
from core.statistics import build_figures, compute_statistics
from models.issue import Severity
from utils.sample_dataset import generate


def test_sample_dataset_end_to_end(tmp_path, settings):
    from core.dataset_loader import load_dataset
    from core.file_scanner import scan_dataset
    root = generate(tmp_path / "s")
    ds = load_dataset(root)
    assert ds.names == ["red", "blue", "green", "yellow"] and ds.splits == ["train", "val", "test"]
    scan_dataset(ds, settings)
    assert ds.counts()[Severity.ERROR] >= 6
    stats = compute_statistics(ds)
    assert stats["total_images"] == len([r for r in ds.records if r.image_path])
    assert len(build_figures(stats)) == 4
    generate_excel(ds, tmp_path / "r.xlsx", stats)
    generate_html(ds, tmp_path / "r.html", stats)
    assert (tmp_path / "r.xlsx").stat().st_size > 0
    assert "<html" in (tmp_path / "r.html").read_text(encoding="utf-8")


def test_segmentation_sample(tmp_path, settings):
    from core.dataset_loader import load_dataset
    from core.file_scanner import scan_dataset
    ds = load_dataset(generate(tmp_path / "seg", segmentation=True, errors=False))
    scan_dataset(ds, settings)
    assert ds.fmt == "segmentation" and ds.counts()[Severity.ERROR] == 0


def test_edit_save_and_export(tmp_path, settings):
    from core.dataset_loader import load_dataset
    from core.file_scanner import scan_dataset
    root = generate(tmp_path / "s")
    ds = load_dataset(root)
    scan_dataset(ds, settings)
    orig = (root / "labels/train/train_000.txt").read_text()
    rec = next(r for r in ds.records if r.name == "train_000.jpg")
    ed = AnnotationEditor(ds, rec)
    ed.change_class(0, 1)
    assert ed.modified and ed.can_undo
    ed.undo(); assert ed.anns[0].class_id == 9
    ed.redo(); assert ed.anns[0].class_id == 1
    new = ed.save(settings)
    assert not [i for i in new if i.severity == Severity.ERROR]
    assert (root / "labels/train/train_000.txt").read_text() == orig      # original untouched
    out = tmp_path / "out"
    opts = ExportOptions(output_dir=str(out), exclude_errors=True)
    plan = plan_export(ds, opts)
    assert any(i.record is rec and i.include and i.corrected for i in plan.items)
    run_export(ds, plan, opts)
    assert (out / "labels/train/train_000.txt").read_text().startswith("1 ")
    assert (out / "data.yaml").exists() and (out / "export_summary.json").exists()
    assert not (out / "images/train/train_003.jpg").exists()   # missing label -> error -> excluded
    assert (root / "images/train/train_003.jpg").exists()      # source untouched
    # corrections reload from the working copy in a new session
    ds2 = load_dataset(root)
    assert rec.key in ds2.corrections


def test_export_refuses_source_folder(tmp_path, settings):
    import pytest
    from core.dataset_loader import load_dataset
    ds = load_dataset(generate(tmp_path / "s", errors=False))
    opts = ExportOptions(output_dir=str(tmp_path / "s"))
    with pytest.raises(ValueError):
        run_export(ds, plan_export(ds, opts), opts)


def test_issue_filter_and_csv(tmp_path, settings):
    from core.dataset_loader import load_dataset
    from core.file_scanner import scan_dataset
    from core.issue_manager import export_csv, filter_issues
    ds = load_dataset(generate(tmp_path / "s"))
    scan_dataset(ds, settings)
    errs = filter_issues(ds.issues, severity="ERROR")
    assert errs and all(i.severity == Severity.ERROR for i in errs)
    assert export_csv(errs, tmp_path / "i.csv") == len(errs)
