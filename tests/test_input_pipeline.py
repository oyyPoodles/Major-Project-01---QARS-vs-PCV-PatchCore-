import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.models.input_pipeline import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    ResizeView,
    TileView,
    build_view,
    to_model_tensor,
)


def test_grayscale_replicated_and_normalised():
    gray = np.full((10, 12), 255, np.uint8)
    t = to_model_tensor(gray)
    assert t.shape == (3, 10, 12)
    for c in range(3):
        assert torch.allclose(t[c], torch.tensor((1 - IMAGENET_MEAN[c]) / IMAGENET_STD[c]))


def test_resize_view_roundtrip_shape():
    v = ResizeView((32, 32))
    img = np.random.randint(0, 255, (40, 90, 3), np.uint8)
    units = v.make_units(img)
    assert len(units) == 1 and units[0].tensor.shape == (3, 32, 32)
    merged = v.merge([np.full((32, 32), 2.5, np.float32)], [1.7], 40, 90)
    assert merged.maps["resize"].shape == (40, 90)
    assert np.allclose(merged.maps["resize"], 2.5) and merged.score == pytest.approx(1.7)


def test_tile_view_units_are_exact_crops():
    v = TileView(64, 0.25, stitch_modes=("max", "center"))
    img = np.random.randint(0, 255, (100, 150), np.uint8)       # grayscale
    units = v.make_units(img)
    tiles = v.tiles(100, 150)
    assert len(units) == len(tiles) == len(v.unit_shapes(100, 150))
    for u, t in zip(units, tiles):
        expected = to_model_tensor(img[t.y0:t.y1, t.x0:t.x1])
        assert torch.equal(u.tensor, expected)
    maps = [np.full((t.height, t.width), float(i), np.float32) for i, t in enumerate(tiles)]
    merged = v.merge(maps, list(range(len(tiles))), 100, 150)
    assert set(merged.maps) == {"max", "center"}
    assert merged.maps["max"].shape == (100, 150)
    assert merged.score == len(tiles) - 1                          # max over tile scores


def test_build_view():
    assert isinstance(build_view({"mode": "resize", "size": [256, 256]}), ResizeView)
    tv = build_view({"mode": "tile", "tile_size": 512, "overlap": 0.25})
    assert tv.stride == 384 and tv.describe()["overlap"] == 0.25
    with pytest.raises(ValueError):
        build_view({"mode": "crop"})
