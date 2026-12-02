"""Dataset split redistribution (train / val / test) without modifying source files."""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

from models.dataset import Dataset, ImageRecord

SPLITS = ("train", "val", "test")


def eligible_records(dataset: Dataset) -> List[ImageRecord]:
    """Return image records that can be assigned to a split."""
    return [r for r in dataset.records if r.image_path is not None]


def split_counts(dataset: Dataset) -> Dict[str, int]:
    """Count image records per split."""
    counts: Dict[str, int] = {s: 0 for s in SPLITS}
    for r in eligible_records(dataset):
        counts[r.split] = counts.get(r.split, 0) + 1
    return counts


def counts_from_percentages(total: int, train_pct: float, val_pct: float,
                            test_pct: float) -> Tuple[int, int, int]:
    """Convert percentages to exact integer counts summing to total (largest remainder)."""
    if total <= 0:
        return 0, 0, 0
    weights = [max(0.0, train_pct), max(0.0, val_pct), max(0.0, test_pct)]
    s = sum(weights)
    if s <= 0:
        raise ValueError("Percentages must sum to more than 0.")
    exact = [total * w / s for w in weights]
    floors = [int(x) for x in exact]
    rem = total - sum(floors)
    order = sorted(range(3), key=lambda i: exact[i] - floors[i], reverse=True)
    for i in order[:rem]:
        floors[i] += 1
    return floors[0], floors[1], floors[2]


def plan_resplit(dataset: Dataset, n_train: int, n_val: int, n_test: int,
                 shuffle: bool = True, seed: Optional[int] = 42) -> Dict[str, str]:
    """Compute {record.key: new_split} for all image records in dataset."""
    recs = eligible_records(dataset)
    if n_train < 0 or n_val < 0 or n_test < 0:
        raise ValueError("Split counts cannot be negative.")
    if n_train + n_val + n_test != len(recs):
        raise ValueError(
            f"Split counts ({n_train} + {n_val} + {n_test} = {n_train + n_val + n_test}) "
            f"must equal total images ({len(recs)})."
        )
    ordered = list(recs)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(ordered)
    assignments: Dict[str, str] = {}
    idx = 0
    for split_name, count in (("train", n_train), ("val", n_val), ("test", n_test)):
        for r in ordered[idx:idx + count]:
            assignments[r.key] = split_name
        idx += count
    return assignments


def apply_resplit(dataset: Dataset, assignments: Dict[str, str]) -> int:
    """Apply split assignments in-memory to dataset records and issues; returns changed count."""
    if not dataset.original_splits:
        dataset.original_splits = {r.key: r.split for r in dataset.records}
    changed = 0
    for r in dataset.records:
        new_sp = assignments.get(r.key)
        if new_sp and r.split != new_sp:
            r.split = new_sp
            changed += 1
    for issue in dataset.issues:
        new_sp = assignments.get(issue.image_path)
        if new_sp:
            issue.split = new_sp
    return changed


def reset_splits(dataset: Dataset) -> int:
    """Restore original splits captured before the first in-memory resplit."""
    if not dataset.original_splits:
        return 0
    return apply_resplit(dataset, dataset.original_splits)

