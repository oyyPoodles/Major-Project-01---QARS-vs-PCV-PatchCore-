"""Image and mask loading helpers shared by all benchmarks.

Model-specific transforms (resize, crop, normalisation) belong to the model
pipelines and are intentionally NOT defined here yet.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .base import MaskStatus, SampleRecord


class MaskUnavailableError(RuntimeError):
    """Raised when ground truth is requested for a sample that has none locally."""


def image_size(path: Path | str) -> tuple[int, int]:
    """(width, height) from the file header, without decoding pixels."""
    with Image.open(path) as im:
        return im.size


def load_image(path: Path | str, mode: str = "RGB") -> np.ndarray:
    """Decode an image to a uint8 array.

    ``mode="RGB"`` replicates grayscale images (e.g. MVTec AD 1 grid/screw/zipper,
    MVTec AD 2 sheet_metal) to three channels so CNN backbones see a uniform
    input. Use ``mode=None`` to keep the native mode.
    """
    with Image.open(path) as im:
        im.load()
        if mode is not None and im.mode != mode:
            im = im.convert(mode)
        return np.asarray(im)


def load_mask(record: SampleRecord) -> np.ndarray:
    """Boolean ground-truth mask (H, W) for a record.

    * anomalous + mask present -> mask > 0
    * normal sample            -> all-False mask with the image's size
    * unlabeled / missing mask -> :class:`MaskUnavailableError` (never assume normal)
    """
    if record.mask_status is MaskStatus.PRESENT:
        with Image.open(record.mask_path) as m:
            return np.asarray(m.convert("L")) > 0
    if record.mask_status is MaskStatus.NOT_APPLICABLE and record.label == 0:
        w, h = image_size(record.image_path)
        return np.zeros((h, w), dtype=bool)
    raise MaskUnavailableError(
        f"No ground truth available for {record.image_path} (status={record.mask_status.value}, "
        f"label={record.label})."
    )
