"""Tests for dataset split redistribution (train / val / test)."""
import pytest

from core.dataset_loader import load_dataset
from core.export_manager import ExportOptions, plan_export, run_export
from core.file_scanner import scan_dataset
from core.split_manager import (
    apply_resplit,
    counts_from_percentages,
    eligible_records,
    plan_resplit,
    reset_splits,
    split_counts,
)
from config.settings import Settings
from utils.sample_dataset import generate


def test_counts_from_percentages_exact_sum():
    for total in (0, 1, 7, 10, 380):
        tr, va, te = counts_from_percentages(total, 70, 20, 10)
        assert tr + va + te == total
        assert tr >= 0 and va >= 0 and te >= 0


def test_plan_and_apply_resplit_and_reset(tmp_path):
    root = generate(tmp_path / "ds")
    ds = load_dataset(root)
    scan_dataset(ds, Settings())

    orig_counts = split_counts(ds)
    total = len(eligible_records(ds))
    assert sum(orig_counts.values()) == total

    n_train, n_val, n_test = counts_from_percentages(total, 60, 20, 20)
    plan = plan_resplit(ds, n_train, n_val, n_test, shuffle=True, seed=123)
    apply_resplit(ds, plan)

    new_counts = split_counts(ds)
    assert new_counts["train"] == n_train
    assert new_counts["val"] == n_val
    assert new_counts["test"] == n_test

    # issues should reflect the updated split of their record
    by_key = {r.key: r.split for r in ds.records}
    for issue in ds.issues:
        if issue.image_path in by_key:
            assert issue.split == by_key[issue.image_path]

    # export writes to the new splits without modifying source
    out = tmp_path / "out_resplit"
    opts = ExportOptions(output_dir=str(out), exclude_errors=False, exclude_duplicates=False)
    eplan = plan_export(ds, opts)
    run_export(ds, eplan, opts)
    assert (out / "images" / "test").is_dir()
    assert (out / "labels" / "test").is_dir()

    # reset restores original splits
    reset_splits(ds)
    assert split_counts(ds) == orig_counts


def test_plan_resplit_validation(tmp_path):
    root = generate(tmp_path / "ds")
    ds = load_dataset(root)
    total = len(eligible_records(ds))
    with pytest.raises(ValueError):
        plan_resplit(ds, total, 1, 0)
    with pytest.raises(ValueError):
        plan_resplit(ds, -1, total + 1, 0)

