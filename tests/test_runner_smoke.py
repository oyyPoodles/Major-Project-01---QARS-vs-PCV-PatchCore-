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


def run(tmp_path, bench, cats, cfg, out="out", **kw):
    reg = DatasetRegistry(tmp_path / "ds", {bench: cats})
    exp = PatchCoreExperiment(cfg, reg, output_root=tmp_path / out, checkpoint_root=tmp_path / "ckpt",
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
    exp2, s2 = run(tmp_path, "mvtec_ad2", ["gizmo"], cfg, out="out2", reuse_checkpoint=True)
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


# ------------------------------------------------ execution management (Phase 7)
def _ad1_cfg(extra=None):
    return config("mvtec_ad1", {"mode": "resize", "size": [64, 64]},
                  deep_merge({"evaluation": {"map_cache": "memory", "figures": False}}, extra or {}))


def test_completed_category_is_never_overwritten(tmp_path):
    build_ad1(tmp_path / "ds")
    exp, s1 = run(tmp_path, "mvtec_ad1", ["widget"], _ad1_cfg())
    out = exp.output_root / "mvtec_ad1" / "widget"
    marker = json.loads((out / "COMPLETE.json").read_text())
    assert marker["config_hash"] and "metrics.json" in marker["files"]
    before = (out / "metrics.json").stat().st_mtime_ns
    _, s2 = run(tmp_path, "mvtec_ad1", ["widget"], _ad1_cfg())          # resume: skipped, untouched
    assert s2["skipped"] and (out / "metrics.json").stat().st_mtime_ns == before
    assert s2["image_auroc"] == s1["image_auroc"]


def test_completed_category_with_other_config_is_refused(tmp_path):
    build_ad1(tmp_path / "ds")
    run(tmp_path, "mvtec_ad1", ["widget"], _ad1_cfg())
    with pytest.raises(RuntimeError, match="config hash"):
        run(tmp_path, "mvtec_ad1", ["widget"], _ad1_cfg({"model": {"num_neighbors": 1}}))


def test_incomplete_run_is_archived_not_deleted(tmp_path):
    build_ad1(tmp_path / "ds")
    stale = tmp_path / "out" / "smoke" / "mvtec_ad1" / "widget"   # <out>/<experiment>/<bench>/<cat>
    stale.mkdir(parents=True)
    (stale / "metadata.json").write_text("{}")              # crashed earlier: no COMPLETE marker
    exp, _ = run(tmp_path, "mvtec_ad1", ["widget"], _ad1_cfg())
    archived = list(stale.parent.glob("widget__archived_*"))
    assert len(archived) == 1 and (archived[0] / "metadata.json").read_text() == "{}"
    assert (stale / "COMPLETE.json").is_file()


def test_config_hash_ignores_runtime_but_not_model():
    from src.experiments.patchcore_runner import config_hash

    a = _ad1_cfg()
    assert config_hash(a) == config_hash(deep_merge(a, {"runtime": {"device": "cuda", "batch_size": 32}}))
    assert config_hash(a) == config_hash(deep_merge(a, {"evaluation": {"figures": True}}))
    assert config_hash(a) != config_hash(deep_merge(a, {"model": {"coreset_sampling_ratio": 0.01}}))
    assert config_hash(a) != config_hash(deep_merge(a, {"runtime": {"allow_tf32": True}}))


def test_checkpoint_from_other_device_type_is_refused(tmp_path):
    import torch

    build_ad1(tmp_path / "ds")
    exp, _ = run(tmp_path, "mvtec_ad1", ["widget"], _ad1_cfg())
    ckpt = next((tmp_path / "ckpt").rglob("widget.pt"))
    blob = torch.load(ckpt, map_location="cpu", weights_only=True)
    blob["extra"]["device_type"] = "cuda"
    torch.save(blob, ckpt)
    with pytest.raises(RuntimeError, match="refusing to mix devices"):
        run(tmp_path, "mvtec_ad1", ["widget"], _ad1_cfg(), out="out_b", reuse_checkpoint=True)


def _load_script(name):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_summary_and_aggregate_use_completed_only(tmp_path):
    build_ad1(tmp_path / "ds")
    exp, _ = run(tmp_path, "mvtec_ad1", ["widget"], _ad1_cfg())
    agg, cli = _load_script("aggregate_results"), _load_script("run_patchcore")
    rows = agg.collect(tmp_path / "out", "smoke", "mvtec_ad1")
    assert len(rows) == 1 and rows[0]["primary_map_mode"] and "aupro@0.3" in rows[0]
    assert cli.completed_hashes(exp.output_root) == {"mvtec_ad1/widget": rows[0]["config_hash"]}
    assert len(cli.rebuild_summary(exp.output_root)) == 1
    (exp.output_root / "mvtec_ad1/widget/COMPLETE.json").unlink()
    assert agg.collect(tmp_path / "out", "smoke", "mvtec_ad1") == []
    assert cli.rebuild_summary(exp.output_root) is None


# ------------------------------------------------ local CPU execution
def test_runtime_overlay_only_allows_execution_keys(tmp_path):
    cli = _load_script("run_patchcore")
    ok = tmp_path / "ok.yaml"
    ok.write_text("runtime: {device: cpu, num_threads: 4, coreset_impl: chunked_exact}\nevaluation: {map_cache: disk}\n")
    assert cli.load_runtime_overlay(ok)["runtime"]["num_threads"] == 4
    for bad in ("model: {coreset_sampling_ratio: 0.01}\n", "evaluation: {num_bins: 10}\n", "input: {size: [128, 128]}\n"):
        p = tmp_path / "bad.yaml"
        p.write_text(bad)
        with pytest.raises(ValueError, match="not allowed"):
            cli.load_runtime_overlay(p)


def test_cpu_env_hides_cuda(tmp_path, monkeypatch):
    cli = _load_script("run_patchcore")
    ov = tmp_path / "cpu.yaml"
    ov.write_text("runtime: {device: cpu, num_threads: 6}\n")
    for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(k, raising=False)
    cli.preconfigure_env(["--runtime", str(ov)])
    import os

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["OMP_NUM_THREADS"] == "6"


def test_coreset_impl_in_hash_and_metadata(tmp_path):
    from src.experiments.patchcore_runner import config_hash

    a = _ad1_cfg()
    b = deep_merge(a, {"runtime": {"coreset_impl": "chunked_exact"}})
    assert config_hash(a) != config_hash(b)                 # original and optimised kept apart
    build_ad1(tmp_path / "ds")
    import torch

    torch.manual_seed(0)
    exp, s_a = run(tmp_path, "mvtec_ad1", ["widget"], a, out="o_a")
    torch.manual_seed(0)
    exp_b, s_b = run(tmp_path, "mvtec_ad1", ["widget"], b, out="o_b")
    meta = json.loads((exp_b.output_root / "mvtec_ad1/widget/metadata.json").read_text())
    assert meta["fit"]["extra"]["coreset_impl"] == "chunked_exact"
    assert meta["runtime"]["coreset_impl"] == "chunked_exact" and meta["runtime"]["cuda_initialized"] is False
    assert meta["resources"]["phases"]["fit"]["wall_s"] > 0 and meta["resources"]["process_peak_rss_os_mb"] > 0
    assert meta["timing_s"]["test_knn_calls"] > 0
    # identical algorithm -> identical memory bank size and metrics
    assert s_a["memory_bank_size"] == s_b["memory_bank_size"] and s_a["image_auroc"] == s_b["image_auroc"]
    assert s_a["aupro@0.3"] == s_b["aupro@0.3"]
