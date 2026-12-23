from src.data.base import MaskStatus
from src.data.mvtec_ad1 import MVTecAD1Adapter


def kinds(index):
    return [i.kind for i in index.issues]


def test_discovers_category(ad1_root):
    assert MVTecAD1Adapter(ad1_root).discover_categories() == ["widget"]


def test_records_and_labels(ad1_root):
    idx = MVTecAD1Adapter(ad1_root).index_category("widget")
    assert idx.split_counts() == {"train": 3, "test": 4}
    train = idx.by_split("train")
    assert all(r.label == 0 and r.mask_status is MaskStatus.NOT_APPLICABLE for r in train)
    by_name = {(r.defect_type, r.filename): r for r in idx.by_split("test")}
    assert by_name[("good", "000.png")].label == 0
    ok = by_name[("crack", "000.png")]
    assert ok.label == 1 and ok.mask_status is MaskStatus.PRESENT
    assert ok.mask_path.name == "000_mask.png"
    assert ok.sample_id == "000" and ok.condition is None


def test_missing_mask_is_flagged_not_normal(ad1_root):
    idx = MVTecAD1Adapter(ad1_root).index_category("widget")
    rec = next(r for r in idx.records if r.filename == "001.png" and r.defect_type == "crack")
    assert rec.label == 1                       # still anomalous
    assert rec.mask_status is MaskStatus.MISSING
    assert "missing_mask" in kinds(idx)


def test_orphan_mask_and_stray_file(ad1_root):
    idx = MVTecAD1Adapter(ad1_root).index_category("widget")
    assert "orphan_mask" in kinds(idx)
    assert any(i.kind == "unexpected_file" and i.path.name == "notes.txt" for i in idx.issues)
    # readme.txt at category level is part of the protocol
    assert not any(i.path is not None and i.path.name == "readme.txt" for i in idx.issues)


def test_missing_category(ad1_root):
    idx = MVTecAD1Adapter(ad1_root).index_category("nope")
    assert idx.records == [] and kinds(idx) == ["missing_category"]


def test_original_filenames_preserved(ad1_root):
    idx = MVTecAD1Adapter(ad1_root).index_category("widget")
    assert all(r.filename == r.image_path.name for r in idx.records)
