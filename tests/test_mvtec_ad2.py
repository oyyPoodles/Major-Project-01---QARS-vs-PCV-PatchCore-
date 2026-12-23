from src.data.base import MaskStatus
from src.data.mvtec_ad1 import MVTecAD1Adapter
from src.data.mvtec_ad2 import MVTecAD2Adapter


def kinds(index):
    return [i.kind for i in index.issues]


def test_discovery_does_not_cross_benchmarks(both_root):
    assert MVTecAD2Adapter(both_root).discover_categories() == ["gizmo"]
    assert MVTecAD1Adapter(both_root).discover_categories() == ["widget"]


def test_split_counts(ad2_root):
    idx = MVTecAD2Adapter(ad2_root).index_category("gizmo")
    assert idx.split_counts() == {"train": 2, "validation": 1, "test_public": 6,
                                  "test_private": 3, "test_private_mixed": 3}


def test_private_sets_are_unlabeled_not_normal(ad2_root):
    idx = MVTecAD2Adapter(ad2_root).index_category("gizmo")
    for split in ("test_private", "test_private_mixed"):
        recs = idx.by_split(split)
        assert recs and all(r.label is None for r in recs)
        assert all(r.mask_status is MaskStatus.WITHHELD for r in recs)
        assert all(r.defect_type is None for r in recs)
    assert {r.condition for r in idx.by_split("test_private_mixed")} == {"mixed"}


def test_conditions_parsed(ad2_root):
    idx = MVTecAD2Adapter(ad2_root).index_category("gizmo")
    bad = {r.filename: r for r in idx.by_split("test_public") if r.label == 1}
    assert bad["001_shift_1.png"].condition == "shift_1"
    assert bad["001_shift_1.png"].sample_id == "001"
    assert bad["000_underexposed.png"].mask_status is MaskStatus.PRESENT
    assert bad["000_underexposed.png"].mask_path.name == "000_underexposed_mask.png"


def test_missing_mask_and_unknown_condition(ad2_root):
    idx = MVTecAD2Adapter(ad2_root).index_category("gizmo")
    rec = next(r for r in idx.records if r.filename == "001_shift_1.png")
    assert rec.label == 1 and rec.mask_status is MaskStatus.MISSING
    assert "missing_mask" in kinds(idx)
    assert "unknown_condition" in kinds(idx)


def test_train_validation_regular_only(ad2_root):
    idx = MVTecAD2Adapter(ad2_root).index_category("gizmo")
    assert {r.condition for r in idx.by_split("train") + idx.by_split("validation")} == {"regular"}
    assert "unexpected_condition" not in kinds(idx)
