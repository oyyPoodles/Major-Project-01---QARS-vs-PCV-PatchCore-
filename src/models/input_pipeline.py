"""Turn an original image into model input "units" and map predictions back.

Two views share one interface so that training and inference always use the
same protocol (a model fitted on tiles is evaluated on tiles, etc.):

* :class:`ResizeView` - the whole image resized to a fixed size (e.g. 256x256 or
  512x512). Aspect ratio is NOT preserved (MVTec AD 2 images are 2.2:1 and 4:1),
  exactly as "direct resize" implies. Maps are bilinearly upsampled back to the
  original resolution.
* :class:`TileView` - overlapping native-resolution tiles (no resizing, no
  padding, see :mod:`src.models.tiling`). Maps are stitched in original
  coordinates; the image score is the maximum of the tile image scores.

Grayscale images are replicated to 3 channels before ImageNet normalisation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .tiling import STITCH_MODES, Tile, generate_tiles, stitch, stride_for_overlap

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_model_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 HxW or HxWx3 -> float32 3xHxW, ImageNet-normalised."""
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected HxW or HxWx3 image, got {img.shape}")
    # torch.from_numpy shares memory and warns on read-only arrays (e.g. np.asarray(PIL image)).
    # Copy only when the array is read-only or non-contiguous (tile crops); otherwise share it.
    # Either way the caller's array is never written: .float() below allocates a new tensor
    # and div_ acts on that tensor only.
    if not (img.flags.writeable and img.flags.c_contiguous):
        img = np.array(img, order="C", copy=True)
    t = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t - mean) / std


@dataclass
class Unit:
    tensor: torch.Tensor          # 3 x h x w
    meta: Any                     # view-specific (None or Tile)


@dataclass
class MergedPrediction:
    score: float                         # image-level anomaly score
    maps: dict[str, np.ndarray]          # stitch mode (or "resize") -> HxW float32 map
    unit_scores: list[float]


class ResizeView:
    kind = "resize"

    def __init__(self, size: tuple[int, int] = (256, 256)) -> None:
        self.size = (int(size[0]), int(size[1]))   # (height, width)
        self.map_modes = ("resize",)

    def describe(self) -> dict:
        return {"mode": "resize", "size_hw": list(self.size), "aspect_ratio_preserved": False}

    def unit_shapes(self, height: int, width: int) -> list[tuple[int, int]]:
        return [self.size]

    def make_units(self, img: np.ndarray) -> list[Unit]:
        pil = Image.fromarray(img)
        resized = np.asarray(pil.resize((self.size[1], self.size[0]), Image.BILINEAR))
        return [Unit(to_model_tensor(resized), None)]

    def merge(self, unit_maps: list[np.ndarray], unit_scores: list[float],
              height: int, width: int) -> MergedPrediction:
        m = torch.from_numpy(unit_maps[0])[None, None]
        up = F.interpolate(m, size=(height, width), mode="bilinear", align_corners=False)[0, 0]
        return MergedPrediction(float(unit_scores[0]), {"resize": up.numpy().astype(np.float32)},
                                list(map(float, unit_scores)))


class TileView:
    kind = "tile"

    def __init__(self, tile_size: int = 512, overlap: float = 0.25, stride: Optional[int] = None,
                 stitch_modes: tuple[str, ...] = ("max",)) -> None:
        self.tile_size = int(tile_size)
        self.stride = int(stride) if stride else stride_for_overlap(self.tile_size, overlap)
        self.overlap = 1 - self.stride / self.tile_size
        bad = [m for m in stitch_modes if m not in STITCH_MODES]
        if bad or not stitch_modes:
            raise ValueError(f"invalid stitch modes {stitch_modes}")
        self.map_modes = tuple(stitch_modes)

    def describe(self) -> dict:
        return {"mode": "tile", "tile_size": self.tile_size, "stride": self.stride,
                "overlap": round(self.overlap, 4), "stitch_modes": list(self.map_modes),
                "primary_stitch_mode": self.map_modes[0], "image_score": "max over tile scores",
                "padding": "none (last tile flush with border)"}

    def tiles(self, height: int, width: int) -> list[Tile]:
        return generate_tiles(height, width, self.tile_size, self.stride)

    def unit_shapes(self, height: int, width: int) -> list[tuple[int, int]]:
        return [(t.height, t.width) for t in self.tiles(height, width)]

    def make_units(self, img: np.ndarray) -> list[Unit]:
        h, w = img.shape[:2]
        return [Unit(to_model_tensor(img[t.y0:t.y1, t.x0:t.x1]), t) for t in self.tiles(h, w)]

    def merge(self, unit_maps: list[np.ndarray], unit_scores: list[float],
              height: int, width: int, tiles: Optional[list[Tile]] = None) -> MergedPrediction:
        tiles = tiles or self.tiles(height, width)
        maps = {mode: stitch(unit_maps, tiles, height, width, mode) for mode in self.map_modes}
        return MergedPrediction(float(max(unit_scores)), maps, list(map(float, unit_scores)))


def build_view(cfg: dict):
    mode = cfg.get("mode", "resize")
    if mode == "resize":
        return ResizeView(tuple(cfg.get("size", (256, 256))))
    if mode == "tile":
        return TileView(cfg.get("tile_size", 512), cfg.get("overlap", 0.25), cfg.get("stride"),
                        tuple(cfg.get("stitch_modes", ("max",))))
    raise ValueError(f"unknown input mode '{mode}'")
