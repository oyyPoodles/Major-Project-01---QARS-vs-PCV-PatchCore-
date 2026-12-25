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


def _reference_tensor(img):
    """Pre-fix formula, computed on a private writable copy."""
    a = np.array(img, copy=True)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    t = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div_(255.0)
    return (t - torch.tensor(IMAGENET_MEAN).view(3, 1, 1)) / torch.tensor(IMAGENET_STD).view(3, 1, 1)


@pytest.mark.parametrize("shape", [(20, 30, 3), (20, 30)])
def test_read_only_array_no_warning_values_preserved(shape):
    import warnings
    img = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    ro = img.copy()
    ro.flags.writeable = False                       # like np.asarray(PIL image)
    with warnings.catch_warnings():
        warnings.simplefilter("error")               # any "not writable" warning fails
        t = to_model_tensor(ro)
    assert torch.equal(t, _reference_tensor(img))
    assert np.array_equal(ro, img) and not ro.flags.writeable   # input untouched


def test_pil_backed_image_through_views_no_warning():
    import warnings
    from PIL import Image
    src = np.random.default_rng(1).integers(0, 256, (70, 90, 3), dtype=np.uint8)
    pil_arr = np.asarray(Image.fromarray(src))       # read-only view of PIL buffer
    before = pil_arr.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ResizeView((32, 32)).make_units(pil_arr)
        units = TileView(32, 0.25).make_units(pil_arr)
    tiles = TileView(32, 0.25).tiles(70, 90)
    for u, t in zip(units, tiles):
        assert torch.equal(u.tensor, _reference_tensor(src[t.y0:t.y1, t.x0:t.x1]))
    assert np.array_equal(pil_arr, before)


def test_writable_contiguous_array_not_copied_or_modified():
    img = np.random.default_rng(2).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    before = img.copy()
    t = to_model_tensor(img)
    assert np.array_equal(img, before)               # caller's array unchanged
    assert torch.equal(t, _reference_tensor(before))
