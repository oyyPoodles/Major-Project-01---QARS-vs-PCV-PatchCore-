"""Dataset statistics via the project's own read-only DatasetRegistry (src/data).

Nothing under Dataset/ is ever written. MVTec AD 2 `test_private*` splits have label=None and
mask_status=withheld: they are reported as unlabeled and are never counted as normal or evaluable.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from dashboard import config

LABEL_NAMES = {0: "normal", 1: "defective", None: "unlabeled"}


def is_private_split(split: str) -> bool:
    return split.startswith("test_private")


def evaluable(records: Iterable) -> list:
    """Records usable for local metrics: labelled only (excludes withheld private-test samples)."""
    return [r for r in records if getattr(r, "label", None) is not None
            and getattr(getattr(r, "mask_status", None), "value", None) != "withheld"]


def registry():
    from src.data.dataset_registry import DatasetRegistry  # project code, read-only

    return DatasetRegistry.from_config(config.DATASET_CONFIG)


def split_rows(index) -> list[dict]:
    """One row per split of a CategoryIndex with label / mask / defect-type counts."""
    rows = []
    by_split: dict[str, list] = {}
    for r in index.records:
        by_split.setdefault(r.split, []).append(r)
    for split, recs in sorted(by_split.items()):
        labels = Counter(r.label for r in recs)
        masks = Counter(r.mask_status.value for r in recs)
        defects = sorted({r.defect_type for r in recs if r.defect_type})
        conds = sorted({r.condition for r in recs if r.condition})
        rows.append({
            "benchmark": index.benchmark, "category": index.category, "split": split,
            "n_images": len(recs), "n_normal": labels.get(0, 0), "n_defective": labels.get(1, 0),
            "n_unlabeled": labels.get(None, 0),
            "masks_present": masks.get("present", 0), "masks_missing": masks.get("missing", 0),
            "masks_withheld": masks.get("withheld", 0),
            "defect_types": ", ".join(d for d in defects if d != "good") or "-",
            "conditions": ", ".join(conds) or "-",
            "private": is_private_split(split),
            "evaluable_locally": len(evaluable(recs)) == len(recs),
        })
    return rows


def dataset_table() -> tuple[pd.DataFrame, list[str]]:
    reg = registry()
    rows, errors = [], []
    for bench in reg.benchmarks:
        for cat in reg.categories(bench):
            try:
                rows += split_rows(reg.load(bench, cat))
            except (OSError, KeyError, ValueError) as exc:
                errors.append(f"{bench}/{cat}: {exc}")
    return pd.DataFrame(rows), errors


def category_records(benchmark: str, category: str) -> pd.DataFrame:
    idx = registry().load(benchmark, category)
    return pd.DataFrame([{
        "split": r.split, "defect_type": r.defect_type, "condition": r.condition,
        "label": r.label, "mask_status": r.mask_status.value, "filename": r.filename,
        "image_path": str(r.image_path), "mask_path": str(r.mask_path) if r.mask_path else None,
    } for r in idx.records])


def thumbnail(path: str | Path, max_side: int = 320):
    """Load a dataset image as a small RGB thumbnail (read-only; path must be inside allowed roots)."""
    from PIL import Image

    p = config.safe_path(path)
    with Image.open(p) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        return im.copy()


def license_excerpt(max_chars: int = 1200) -> Optional[str]:
    root = config.dataset_root()
    if root is None:
        return None
    p = root / "license.txt"
    try:
        return config.safe_path(p).read_text(encoding="utf-8", errors="replace")[:max_chars]
    except (OSError, PermissionError):
        return None
