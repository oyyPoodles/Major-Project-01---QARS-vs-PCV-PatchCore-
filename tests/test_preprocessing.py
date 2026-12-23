import pytest

from src.data.mvtec_ad1 import MVTecAD1Adapter
from src.data.mvtec_ad2 import MVTecAD2Adapter
from src.data.preprocessing import MaskUnavailableError, load_image, load_mask


def test_grayscale_promoted_to_rgb(ad2_root):
    rec = MVTecAD2Adapter(ad2_root).index_category("gizmo").by_split("train")[0]
    assert load_image(rec.image_path).shape == (12, 16, 3)
    assert load_image(rec.image_path, mode=None).shape == (12, 16)


def test_masks(ad1_root):
    idx = MVTecAD1Adapter(ad1_root).index_category("widget")
    normal = idx.by_split("train")[0]
    assert not load_mask(normal).any() and load_mask(normal).shape == (12, 16)
    anom = next(r for r in idx.records if r.filename == "000.png" and r.defect_type == "crack")
    assert load_mask(anom).sum() == 16
    missing = next(r for r in idx.records if r.filename == "001.png" and r.defect_type == "crack")
    with pytest.raises(MaskUnavailableError):
        load_mask(missing)


def test_withheld_mask_raises(ad2_root):
    rec = MVTecAD2Adapter(ad2_root).index_category("gizmo").by_split("test_private")[0]
    with pytest.raises(MaskUnavailableError):
        load_mask(rec)
