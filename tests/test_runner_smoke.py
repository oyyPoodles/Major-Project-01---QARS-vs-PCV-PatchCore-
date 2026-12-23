"""End-to-end smoke tests of the experiment runner on tiny synthetic benchmarks.

Uses an untrained ResNet-18 (no downloads); numbers are meaningless, only the
pipeline, protocol guards and output files are tested.
"""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("anomalib")

from conftest import write_img  # noqa: E402
from PIL import Image  # noqa: E402

from src.data.dataset_registry import DatasetRegistry  # noqa: E402
from src.experiments.patchcore_runner import (  # noqa: E402
    PATCHCORE_DEFAULTS,
    PatchCoreExperiment,
    deep_merge,
)

CONDS = ("regular", "overexposed", "shift_1")


def _defect(root, rel, size, box, value=255, mode="L"):
    w, h = size
    arr = np.full((h, w) if mode == "L" else (h, w, 3), 90, np.uint8)
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = value
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode).save(p)
    m = np.zeros((h, w), np.uint8)
    m[y0:y1, x0:x1] = 255
    return m


def build_ad2(root, size=(160, 96)):
    c = root / "gizmo"
    for i in range(4):
        write_img(c / f"train/good/{i:03d}_regular.png", size, "L", 90)
    for i in range(2):
        write_img(c / f"validation/good/{i:03d}_regular.png", size, "L", 90)
    for cond in CONDS:
        for i in range(2):
            write_img(c / f"test_public/good/{i:03d}_{cond}.png", size, "L", 90)
        for i in range(2):
            m = _defect(c, f"test_public/bad/{i:03d}_{cond}.png", size, (20 + 30 * i, 30, 30 + 30 * i, 40))
            mp = c / f"test_public/ground_truth/bad/{i:03d}_{cond}_mask.png"
            mp.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(m, "L").save(mp)
    for i in range(2):
        write_img(c / f"test_private/{i:03d}_regular.png", size, "L", 90)
        write_img(c / f"test_private_mixed/{i:03d}_mixed.png", size, "L", 90)
    return root


def build_ad1(root, size=(72, 72)):
    c = root / "widget"
    for i in range(4):
        write_img(c / f"train/good/{i:03d}.png", size, "RGB", 90)
    for i in range(2):
        write_img(c / f"test/good/{i:03d}.png", size, "RGB", 90)
    for d in ("crack", "hole"):
        for i in range(2):
            m = _defect(c, f"test/{d}/{i:03d}.png", size, (10, 10, 20 + 10 * i, 20), mode="RGB")
            mp = c / f"ground_truth/{d}/{i:03d}_mask.png"
            mp.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(m, "L").save(mp)
    return root


def config(bench, input_cfg, extra=None):
    base = yaml.safe_load(PATCHCORE_DEFAULTS.read_text())
    over = {"experiment": {"name": "smoke"}, "benchmark": bench,
            "model": {"backbone": "resnet18", "pre_trained": False, "num_neighbors": 3,
                      "max_candidate_patches": 300},
            "input": input_cfg,
            "runtime": {"device": "cpu", "batch_size": 4},
            "evaluation": {"num_bins": 1024, "map_cache": "disk",
                           "aupro_fpr_limits": [0.05] if bench == "mvtec_ad2" else [0.30]}}
    return deep_merge(deep_merge(base, over), extra or {})


def run(tmp_path, bench, cats, cfg, **kw):
    reg = DatasetRegistry(tmp_path / "ds", {bench: cats})
    exp = PatchCoreExperiment(cfg, reg, output_root=tmp_path / "out", checkpoint_root=tmp_path / "ckpt",
                              progress=False, **kw)
    return exp, exp.run_category(cats[0])


def test_ad2_tiled_end_to_end(tmp_path):
    build_ad2(tmp_path / "ds")
    cfg = config("mvtec_ad2", {"mode": "tile", "tile_size": 64, "overlap": 0.25,
                               "stitch_modes": ["max", "center", "mean"]})
    exp, summary = run(tmp_path, "mvtec_ad2", ["gizmo"], cfg)
    out = exp.output_root / "mvtec_ad2" / "gizmo"
    for f in ("metrics.json", "metadata.json", "per_image.csv", "tiles.csv", "validation_scores.csv",
              "config_resolved.yaml", "figures/image_score_hist.png", "figures/examples_00.png"):
        assert (out / f).is_file(), f
    assert not (out / "_map_cache").exists()                 # full-res map cache cleaned up
    met = json.loads((out / "metrics.json").read_text())
    assert set(met["pixel"]) == {"max", "center", "mean"}
    groups = set(met["image"])
    assert {"all", "seen_lighting", "unseen_lighting"} <= groups
    assert {f"condition={c}" for c in CONDS} <= groups
    assert "aupro@0.05" in met["pixel"]["max"]["all"] and "aupro@0.3" not in met["pixel"]["max"]["all"]
    assert "val_mean_plus_3std" in met["thresholds"]["image"]
    assert "val_mean_plus_3std" in met["confusion"]["pixel"]["max"]
    df = pd.read_csv(out / "per_image.csv")
    assert len(df) == 12 and set(df["split"]) == {"test_public"}       # private sets never used
    assert (df["n_units"] == 6).all()                                   # 160x96 with 64/48 tiles
    tiles = pd.read_csv(out / "tiles.csv")
    assert len(tiles) == 6 and tiles["x0"].max() + 64 == 160
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["data"]["train_conditions"] == ["regular"]
    assert meta["fit"]["n_candidates"] <= 300 + meta["fit"]["n_units"]
    assert meta["environment"]["packages"]["anomalib"]
    assert summary["memory_bank_size"] == meta["fit"]["memory_bank_size"]


def test_reuse_checkpoint_reproduces_metrics(tmp_path):
    build_ad2(tmp_path / "ds")
    cfg = config("mvtec_ad2", {"mode": "resize", "size": [64, 64]}, {"evaluation": {"figures": False}})
    import torch

    torch.manual_seed(0)
    exp, s1 = run(tmp_path, "mvtec_ad2", ["gizmo"], cfg)
    torch.manual_seed(0)                                     # identical random backbone
    exp2, s2 = run(tmp_path, "mvtec_ad2", ["gizmo"], cfg, reuse_checkpoint=True)
    assert s1["image_auroc"] == s2["image_auroc"] and s1["aupro@0.05"] == s2["aupro@0.05"]
    meta = json.loads((exp2.output_root / "mvtec_ad2/gizmo/metadata.json").read_text())
    assert meta["timing_s"]["fit_reused_checkpoint"]


def test_ad1_resize_end_to_end(tmp_path):
    build_ad1(tmp_path / "ds")
    cfg = config("mvtec_ad1", {"mode": "resize", "size": [64, 64]}, {"evaluation": {"map_cache": "memory"}})
    exp, _ = run(tmp_path, "mvtec_ad1", ["widget"], cfg)
    met = json.loads((exp.output_root / "mvtec_ad1/widget/metrics.json").read_text())
    assert {"all", "defect=crack", "defect=hole"} == set(met["image"])
    assert met["image"]["defect=crack"]["n_normal"] == 2 and met["image"]["defect=crack"]["n_anomalous"] == 2
    assert "aupro@0.3" in met["pixel"]["resize"]["all"]
    assert list(met["thresholds"]["image"]) == ["oracle_f1_test"]     # AD1 has no validation split


def test_refuses_dataset_with_issues(tmp_path, ad2_root):
    # conftest ad2_root has a missing mask / unknown condition -> runner must refuse
    reg = DatasetRegistry(ad2_root, {"mvtec_ad2": ["gizmo"]})
    cfg = config("mvtec_ad2", {"mode": "resize", "size": [64, 64]})
    exp = PatchCoreExperiment(cfg, reg, output_root=tmp_path / "o", checkpoint_root=tmp_path / "c", progress=False)
    with pytest.raises(RuntimeError, match="indexing issues"):
        exp.run_category("gizmo")
