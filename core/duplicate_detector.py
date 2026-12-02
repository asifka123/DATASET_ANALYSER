"""Exact (SHA-256) and near (perceptual hash) duplicate detection."""
from __future__ import annotations

import os
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from models.dataset import DuplicateGroup
from utils.file_utils import CancelFlag, ProgressFn, sha256_file


def find_exact_duplicates(paths: Sequence[str], progress: Optional[ProgressFn] = None,
                          cancel: Optional[CancelFlag] = None) -> List[DuplicateGroup]:
    cancel = cancel or CancelFlag()
    by_size: Dict[int, List[str]] = defaultdict(list)
    for p in paths:
        try:
            by_size[os.path.getsize(p)].append(p)
        except OSError:
            continue
    candidates = [p for g in by_size.values() if len(g) > 1 for p in g]  # only hash same-size files
    by_hash: Dict[str, List[str]] = defaultdict(list)
    for i, p in enumerate(candidates):
        cancel.check()
        if progress and i % 20 == 0:
            progress(i, len(candidates), "Hashing images (SHA-256)")
        try:
            by_hash[sha256_file(__import__("pathlib").Path(p))].append(p)
        except OSError:
            continue
    return [DuplicateGroup("exact", sorted(g)) for g in by_hash.values() if len(g) > 1]


def _phash_int(path: str) -> Optional[int]:
    import imagehash
    try:
        with Image.open(path) as im:
            im.draft("L", (128, 128))
            return int(str(imagehash.phash(im.convert("L"))), 16)
    except Exception:  # noqa: BLE001
        return None


def find_near_duplicates(paths: Sequence[str], threshold: int = 5,
                         progress: Optional[ProgressFn] = None,
                         cancel: Optional[CancelFlag] = None,
                         exclude_groups: Optional[Sequence[DuplicateGroup]] = None,
                         batch: int = 256) -> List[DuplicateGroup]:
    """Group visually similar images (pHash Hamming distance <= threshold).

    Exact duplicates are collapsed to one representative so near groups don't repeat them.
    """
    cancel = cancel or CancelFlag()
    skip = set()
    for g in exclude_groups or []:
        skip.update(g.paths[1:])
    items = [p for p in paths if p not in skip]
    hashes: List[int] = []
    valid: List[str] = []
    for i, p in enumerate(items):
        cancel.check()
        if progress and i % 20 == 0:
            progress(i, len(items), "Computing perceptual hashes")
        h = _phash_int(p)
        if h is not None:
            hashes.append(h)
            valid.append(p)
    n = len(valid)
    if n < 2:
        return []
    arr = np.array(hashes, dtype=np.uint64)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    min_dist: Dict[int, int] = {}
    for start in range(0, n, batch):                      # batch processing
        cancel.check()
        if progress:
            progress(start, n, "Comparing hashes")
        for i in range(start, min(start + batch, n - 1)):
            x = arr[i + 1:] ^ arr[i]
            bits = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
            for j in np.nonzero(bits <= threshold)[0]:
                a, b = find(i), find(int(j) + i + 1)
                if a != b:
                    parent[b] = a
                d = int(bits[j])
                min_dist[i] = min(d, min_dist.get(i, d))
    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    out = []
    for members in groups.values():
        if len(members) > 1:
            dist = max((min_dist.get(m, 0) for m in members), default=0)
            out.append(DuplicateGroup("near", sorted(valid[m] for m in members), dist))
    return out


def keep_one(dataset, group: DuplicateGroup, keep_path: str) -> None:
    """Record the user's choice: keep one image, mark the rest for exclusion on export."""
    for p in group.paths:
        if p == keep_path:
            dataset.duplicate_excluded.discard(p)
        else:
            dataset.duplicate_excluded.add(p)
