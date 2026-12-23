"""Overlapping tile generation and anomaly-map stitching for high-resolution images.

Design decisions (tested in tests/test_tiling.py):

* **No padding.** Tile start positions are ``0, stride, 2*stride, ...``; when the
  last regular tile would not reach the image border, one extra tile is placed
  flush with the border (start = length - tile). Every pixel is therefore covered
  by at least one tile containing only real image content, so no artificial
  padding values enter the feature extractor. The last tile overlaps its
  neighbour by more than the nominal overlap.
* If an image side is shorter than the tile size, the tile shrinks to that side
  (one tile along that axis); the CNN accepts the smaller input.
* Coordinates are in the original image pixel grid: (y0, x0, height, width).

Stitching strategies for overlapping per-tile anomaly maps:

``max``    (default) per pixel, the maximum over all tiles covering it. A strong
           response in any tile is never diluted. Known bias: in overlap bands a
           normal pixel takes the max of 2-4 estimates, so normal scores can be
           slightly higher there than elsewhere.
``center`` per pixel, the value from the covering tile in which the pixel lies
           farthest from an interior tile edge (image borders do not count as
           edges). No averaging, no max-bias, and the pixel always comes from the
           tile giving it the most spatial context. Ties -> first tile.
``mean``   per-pixel average over covering tiles. Provided for comparison only;
           it can attenuate a response that only one tile detects.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

STITCH_MODES = ("max", "center", "mean")


@dataclass(frozen=True)
class Tile:
    index: int
    row: int
    col: int
    y0: int
    x0: int
    height: int
    width: int

    @property
    def y1(self) -> int:
        return self.y0 + self.height

    @property
    def x1(self) -> int:
        return self.x0 + self.width

    def to_dict(self) -> dict:
        return asdict(self)


def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    """Start offsets along one axis covering ``[0, length)`` without padding."""
    if length <= 0 or tile <= 0 or stride <= 0:
        raise ValueError("length, tile and stride must be positive")
    if length <= tile:
        return [0]
    if stride > tile:
        raise ValueError("stride > tile would leave gaps")
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


def generate_tiles(height: int, width: int, tile_size: int, stride: int) -> list[Tile]:
    th, tw = min(tile_size, height), min(tile_size, width)
    ys = tile_starts(height, th, stride)
    xs = tile_starts(width, tw, stride)
    tiles = []
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            tiles.append(Tile(len(tiles), r, c, y, x, th, tw))
    return tiles


def stride_for_overlap(tile_size: int, overlap: float) -> int:
    """e.g. tile 512, overlap 0.25 -> stride 384."""
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    return max(1, int(round(tile_size * (1 - overlap))))


def coverage_count(height: int, width: int, tiles: list[Tile]) -> np.ndarray:
    cov = np.zeros((height, width), dtype=np.int32)
    for t in tiles:
        cov[t.y0:t.y1, t.x0:t.x1] += 1
    return cov


def _edge_distance(t: Tile, height: int, width: int) -> np.ndarray:
    """Distance of each tile pixel to the nearest *interior* tile edge."""
    inf = np.iinfo(np.int32).max
    ys = np.arange(t.height, dtype=np.int64)
    xs = np.arange(t.width, dtype=np.int64)
    top = ys if t.y0 > 0 else np.full_like(ys, inf)
    bottom = (t.height - 1 - ys) if t.y1 < height else np.full_like(ys, inf)
    left = xs if t.x0 > 0 else np.full_like(xs, inf)
    right = (t.width - 1 - xs) if t.x1 < width else np.full_like(xs, inf)
    dy = np.minimum(top, bottom)[:, None]
    dx = np.minimum(left, right)[None, :]
    return np.minimum(dy, dx)


def stitch(tile_maps: list[np.ndarray], tiles: list[Tile], height: int, width: int,
           mode: str = "max") -> np.ndarray:
    """Combine per-tile maps (each tile.height x tile.width) into one H x W map."""
    if mode not in STITCH_MODES:
        raise ValueError(f"Unknown stitch mode '{mode}'. Choose from {STITCH_MODES}.")
    if len(tile_maps) != len(tiles):
        raise ValueError("tile_maps and tiles differ in length")
    for m, t in zip(tile_maps, tiles):
        if m.shape != (t.height, t.width):
            raise ValueError(f"tile map shape {m.shape} != tile {t.height}x{t.width}")

    if mode == "max":
        out = np.full((height, width), -np.inf, dtype=np.float32)
        for m, t in zip(tile_maps, tiles):
            np.maximum(out[t.y0:t.y1, t.x0:t.x1], m, out=out[t.y0:t.y1, t.x0:t.x1])
    elif mode == "mean":
        acc = np.zeros((height, width), dtype=np.float64)
        cnt = np.zeros((height, width), dtype=np.int32)
        for m, t in zip(tile_maps, tiles):
            acc[t.y0:t.y1, t.x0:t.x1] += m
            cnt[t.y0:t.y1, t.x0:t.x1] += 1
        out = np.full((height, width), -np.inf, dtype=np.float32)
        np.divide(acc, cnt, out=out, where=cnt > 0, casting="unsafe")
    else:  # center
        out = np.full((height, width), -np.inf, dtype=np.float32)
        best = np.full((height, width), -1, dtype=np.int64)
        for m, t in zip(tile_maps, tiles):
            d = _edge_distance(t, height, width)
            region_best = best[t.y0:t.y1, t.x0:t.x1]
            take = d > region_best
            region_best[take] = d[take]
            out[t.y0:t.y1, t.x0:t.x1][take] = m[take]
    if np.isinf(out).any():
        raise RuntimeError("Stitched map has uncovered pixels; tiles do not cover the image.")
    return out
