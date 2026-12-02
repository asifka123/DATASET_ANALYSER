"""data.yaml reading/writing helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


def read_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def find_yaml(root: Path) -> Optional[Path]:
    for name in ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml"):
        p = root / name
        if p.is_file():
            return p
    for p in sorted(root.glob("*.y*ml")):
        if p.is_file():
            try:
                d = read_yaml(p)
            except Exception:
                continue
            if "names" in d or "train" in d:
                return p
    return None


def parse_names(data: Dict[str, Any]) -> List[str]:
    names = data.get("names")
    if isinstance(names, dict):
        try:
            items = sorted(((int(k), str(v)) for k, v in names.items()))
        except (TypeError, ValueError):
            return [str(v) for v in names.values()]
        out = [f"class_{i}" for i in range(items[-1][0] + 1)] if items else []
        for k, v in items:
            out[k] = v
        return out
    if isinstance(names, (list, tuple)):
        return [str(n) for n in names]
    nc = data.get("nc")
    if isinstance(nc, int) and nc > 0:
        return [f"class_{i}" for i in range(nc)]
    return []


def split_paths(data: Dict[str, Any]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for key, split in (("train", "train"), ("val", "val"), ("valid", "val"),
                       ("validation", "val"), ("test", "test")):
        v = data.get(key)
        if v is None or split in out:
            continue
        out[split] = [str(x) for x in v] if isinstance(v, (list, tuple)) else [str(v)]
    return out


def write_yaml(path: Path, names: List[str], splits: Dict[str, str]) -> None:
    doc: Dict[str, Any] = {"path": ".", **splits, "nc": len(names),
                           "names": {i: n for i, n in enumerate(names)}}
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True)
