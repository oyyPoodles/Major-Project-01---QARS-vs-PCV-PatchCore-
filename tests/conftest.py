"""Synthetic MVTec AD 1 / AD 2 trees with deliberate defects for unit tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REAL_DATASET = PROJECT_ROOT / "Dataset"


def write_img(path: Path, size=(16, 12), mode="RGB", value=128) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    shape = (h, w, 3) if mode == "RGB" else (h, w)
    Image.fromarray(np.full(shape, value, dtype=np.uint8), mode).save(path)
    return path


def write_mask(path: Path, size=(16, 12), box=(2, 2, 6, 6), values=(0, 255)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    arr = np.full((h, w), values[0], dtype=np.uint8)
    if box is not None:
        x0, y0, x1, y1 = box
        arr[y0:y1, x0:x1] = values[1]
    Image.fromarray(arr, "L").save(path)
    return path


@pytest.fixture
def ad1_root(tmp_path: Path) -> Path:
    """MVTec AD 1 layout, category 'widget'.

    Deliberate defects: test/crack/001.png has no mask; orphan mask 099;
    test/crack/002.png is corrupted; a stray notes.txt in train/good.
    """
    root = tmp_path / "ds"
    c = root / "widget"
    for i in range(3):
        write_img(c / "train/good" / f"{i:03d}.png")
    (c / "train/good/notes.txt").write_text("stray")
    write_img(c / "test/good/000.png")
    write_img(c / "test/crack/000.png")
    write_mask(c / "ground_truth/crack/000_mask.png")
    write_img(c / "test/crack/001.png")                        # mask missing
    p = c / "test/crack/002.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\nnot really a png")          # corrupted
    write_mask(c / "ground_truth/crack/002_mask.png")
    write_mask(c / "ground_truth/crack/099_mask.png")            # orphan
    (c / "readme.txt").write_text("x")
    return root


@pytest.fixture
def ad2_root(tmp_path: Path) -> Path:
    """MVTec AD 2 layout, category 'gizmo'.

    Deliberate defects: 001_shift_1 (bad) lacks a mask; mask of 000_regular has
    the wrong size; an unknown condition file 005_foggy.png in test_public/good.
    """
    root = tmp_path / "ds2"
    c = root / "gizmo"
    for i in range(2):
        write_img(c / "train/good" / f"{i:03d}_regular.png", mode="L")
    write_img(c / "validation/good/000_regular.png", mode="L")
    for cond in ("regular", "overexposed"):
        write_img(c / "test_public/good" / f"000_{cond}.png", mode="L")
    write_img(c / "test_public/good/005_foggy.png", mode="L")
    write_img(c / "test_public/bad/000_regular.png", mode="L")
    write_mask(c / "test_public/ground_truth/bad/000_regular_mask.png", size=(8, 8))  # wrong size
    write_img(c / "test_public/bad/000_underexposed.png", mode="L")
    write_mask(c / "test_public/ground_truth/bad/000_underexposed_mask.png")
    write_img(c / "test_public/bad/001_shift_1.png", mode="L")                       # missing mask
    for i in range(3):
        write_img(c / "test_private" / f"{i:03d}_regular.png", mode="L")
        write_img(c / "test_private_mixed" / f"{i:03d}_mixed.png", mode="L")
    return root


@pytest.fixture
def both_root(tmp_path: Path, ad1_root: Path, ad2_root: Path) -> Path:
    """AD 1 and AD 2 categories side by side in one root (like the real Dataset/)."""
    import shutil

    root = tmp_path / "both"
    shutil.copytree(ad1_root / "widget", root / "widget")
    shutil.copytree(ad2_root / "gizmo", root / "gizmo")
    (root / "empty_dir").mkdir()
    return root
