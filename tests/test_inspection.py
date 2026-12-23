import json

import pandas as pd

from src.data.dataset_inspection import inspect_indices, make_figures, write_reports
from src.data.dataset_registry import DatasetRegistry


def run(root, decode=True):
    reg = DatasetRegistry(root, {"mvtec_ad1": ["widget"], "mvtec_ad2": ["gizmo"]})
    idx = reg.load_selection()
    return inspect_indices(idx, root, decode=decode, workers=2, manifest=reg.verify_manifest(),
                           progress=False)


def test_detects_corrupted_image(both_root):
    res = run(both_root)
    bad = res.records[~res.records["readable"]]
    assert list(bad["filename"]) == ["002.png"]
    assert any(i.kind == "unreadable_image" for i in res.issues)


def test_mask_size_mismatch_and_stats(both_root):
    res = run(both_root)
    df = res.records
    mm = df[df["filename"] == "000_regular.png"]
    mm = mm[mm["split"] == "test_public"]
    mm = mm[mm["label"] == 1].iloc[0]
    assert mm["mask_size_match"] == False  # noqa: E712
    assert any(i.kind == "mask_size_mismatch" for i in res.issues)
    ok = df[(df["benchmark"] == "mvtec_ad1") & (df["filename"] == "000.png") & (df["defect_type"] == "crack")].iloc[0]
    assert ok["mask_binary"] == True and ok["mask_regions"] == 1  # noqa: E712
    assert abs(ok["anomaly_fraction"] - 16 / (16 * 12)) < 1e-9


def test_quick_mode_skips_decode(both_root):
    res = run(both_root, decode=False)
    assert res.records["mean_intensity"].isna().all()
    # header of the corrupted file is still parsed or fails gracefully; never raises
    assert len(res.records) == 7 + 15


def test_reports_written(both_root, tmp_path):
    res = run(both_root)
    out = tmp_path / "out"
    summary = write_reports(res, out)
    for name in ("records.csv", "issues.csv", "category_summary.csv", "summary.json", "summary.md"):
        assert (out / name).is_file()
    loaded = json.loads((out / "summary.json").read_text())
    ad2 = loaded["benchmarks"]["mvtec_ad2"]
    assert ad2["n_unlabeled"] == 6
    assert ad2["label_counts_by_split"]["test_private"] == {"normal": 0, "anomalous": 0, "unlabeled": 3}
    assert ad2["masks"]["missing"] == 1 and ad2["masks"]["withheld_samples"] == 6
    assert summary["benchmarks"]["mvtec_ad1"]["masks"]["missing"] == 1
    cat = pd.read_csv(out / "category_summary.csv")
    assert set(cat["split"]) == {"train", "test", "validation", "test_public", "test_private",
                                 "test_private_mixed"}


def test_tiny_mask_survives_thumbnail(tmp_path):
    from conftest import write_mask
    from src.data.dataset_inspection import _thumb_mask

    p = write_mask(tmp_path / "m.png", size=(1000, 1000), box=(500, 500, 502, 502))  # 4 pixels
    assert _thumb_mask(p, (100, 100)).any()


def test_figures(both_root, tmp_path):
    res = run(both_root)
    figs = make_figures(res, tmp_path / "out")
    names = {p.name for p in figs}
    assert "image_counts.png" in names
    assert "samples_mvtec_ad1_widget.png" in names
    assert "conditions_mvtec_ad2_gizmo.png" in names
    assert all(p.is_file() for p in figs)
