import numpy as np
import pytest

from src.models.tiling import (
    coverage_count,
    generate_tiles,
    stitch,
    stride_for_overlap,
    tile_starts,
)


def test_stride_for_overlap():
    assert stride_for_overlap(512, 0.25) == 384
    with pytest.raises(ValueError):
        stride_for_overlap(512, 1.0)


@pytest.mark.parametrize("length,expected", [
    (2232, [0, 384, 768, 1152, 1536, 1720]),   # can width: last tile flush with border
    (1280, [0, 384, 768]),                      # exact fit: no extra tile
    (1024, [0, 384, 512]),                      # can height
    (512, [0]),
    (300, [0]),                                 # shorter than tile
])
def test_tile_starts(length, expected):
    assert tile_starts(length, min(512, length), 384) == expected


def test_stride_larger_than_tile_rejected():
    with pytest.raises(ValueError):
        tile_starts(2000, 256, 384)


@pytest.mark.parametrize("h,w,n", [(1024, 2232, 18), (1056, 4224, 33), (900, 900, 9), (300, 700, 2)])
def test_full_coverage_no_padding(h, w, n):
    tiles = generate_tiles(h, w, 512, 384)
    assert len(tiles) == n
    for t in tiles:                                  # every tile inside the image (no padding)
        assert 0 <= t.y0 and t.y1 <= h and 0 <= t.x0 and t.x1 <= w
        assert t.height == min(512, h) and t.width == min(512, w)
    cov = coverage_count(h, w, tiles)
    assert cov.min() >= 1                            # edges included
    assert cov[-1, -1] >= 1 and cov[0, -1] >= 1 and cov[-1, 0] >= 1


def test_small_image_single_shrunken_tile():
    tiles = generate_tiles(100, 120, 512, 384)
    assert len(tiles) == 1 and (tiles[0].height, tiles[0].width) == (100, 120)


def _coord_maps(tiles, h, w):
    grid = np.arange(h * w, dtype=np.float32).reshape(h, w)
    return grid, [grid[t.y0:t.y1, t.x0:t.x1].copy() for t in tiles]


@pytest.mark.parametrize("mode", ["max", "center", "mean"])
def test_stitch_preserves_coordinates(mode):
    h, w = 130, 270
    tiles = generate_tiles(h, w, 64, 48)
    grid, maps = _coord_maps(tiles, h, w)
    np.testing.assert_array_equal(stitch(maps, tiles, h, w, mode), grid)


def test_max_keeps_strong_single_tile_response_mean_dilutes_it():
    h, w = 64, 112
    tiles = generate_tiles(h, w, 64, 48)          # x starts 0, 48 -> overlap 16 px
    assert len(tiles) == 2
    maps = [np.zeros((64, 64), np.float32) for _ in tiles]
    # spike in the overlap seen by tile 1 only (e.g. border-truncated context in tile 0)
    maps[1][30, 5] = 10.0                          # global x = 53
    assert stitch(maps, tiles, h, w, "max")[30, 53] == 10.0
    assert stitch(maps, tiles, h, w, "mean")[30, 53] == 5.0


def test_center_uses_most_central_tile():
    h, w = 64, 112
    tiles = generate_tiles(h, w, 64, 48)          # overlap columns 48..63
    maps = [np.full((64, 64), 1.0, np.float32), np.full((64, 64), 2.0, np.float32)]
    out = stitch(maps, tiles, h, w, "center")
    assert out[10, 50] == 1.0                      # closer to tile-0 interior (its right edge at 63)
    assert out[10, 61] == 2.0                      # closer to tile-1 interior (its left edge at 48)
    assert out[10, 5] == 1.0 and out[10, 100] == 2.0


def test_center_ignores_image_border_edges():
    # Pixel on the top image border inside the horizontal overlap must not be
    # decided by the (non-interior) top edge.
    h, w = 64, 112
    tiles = generate_tiles(h, w, 64, 48)
    maps = [np.full((64, 64), 1.0, np.float32), np.full((64, 64), 2.0, np.float32)]
    out = stitch(maps, tiles, h, w, "center")
    assert out[0, 50] == 1.0 and out[0, 61] == 2.0


def test_stitch_validation():
    tiles = generate_tiles(64, 112, 64, 48)
    with pytest.raises(ValueError):
        stitch([np.zeros((64, 64))], tiles, 64, 112)
    with pytest.raises(ValueError):
        stitch([np.zeros((64, 64)), np.zeros((64, 64))], tiles, 64, 112, "median")
    with pytest.raises(RuntimeError):              # uncovered pixels
        stitch([np.zeros((64, 64))], tiles[:1], 64, 112)
