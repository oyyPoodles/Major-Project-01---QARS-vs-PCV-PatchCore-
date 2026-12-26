"""Tests for the read-only dashboard services (dashboard/services). Synthetic files only, in tmp_path."""

import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("yaml")

from dashboard import config  # noqa: E402
from dashboard.services import data_loader as dl  # noqa: E402
from dashboard.services import experiment_reader as er  # noqa: E402
from dashboard.services import metrics as M  # noqa: E402
from dashboard.services import project_status as ps  # noqa: E402
from dashboard.services import resource_reader as rr  # noqa: E402

HASH = "5d01bfb512e41dcf"


@pytest.fixture(autouse=True)
def allow_tmp(monkeypatch, tmp_path):
    """Let safe_path accept the test's tmp_path (the project root stays allowed)."""
    monkeypatch.setattr(config, "allowed_roots", lambda: [config.PROJECT_ROOT, tmp_path])


def make_category(root: Path, exp="exp", bench="mvtec_ad1", cat="bottle", image_auroc=0.99, pixel=0.98,
                  aupro=0.95, limit=0.3, marker=True, chash=HASH, marker_hash=None, n_test=10,
                  infer_total=5.0, fit=100.0, drop_pixel=False) -> Path:
    d = root / exp / bench / cat
    d.mkdir(parents=True)
    key = f"aupro@{limit:g}"
    pix = {"pixel_auroc": pixel, key: aupro, "n_regions": 12,
           f"aupro_by_region_size@{limit:g}": {
               "small": {"aupro": 0.8, "n_regions": 3, "area_range_px": [0, 1024]},
               "medium": {"aupro": 0.9, "n_regions": 20, "area_range_px": [1024, 16384]}}}
    metrics = {"image": {"all": {"image_auroc": image_auroc, "n_normal": 4, "n_anomalous": 6},
                         "defect=crack": {"image_auroc": 1.0, "n_normal": 4, "n_anomalous": 6},
                         "defect=hole": {"image_auroc": 0.9, "n_normal": 4, "n_anomalous": 12}},
               "pixel": {"resize": {"all": {} if drop_pixel else pix}},
               "primary_map_mode": "resize", "aupro_fpr_limits": [limit],
               "confusion": {"image": {"oracle_f1_test": {"all": {"threshold": 1.5, "tn": 3, "fp": 1, "fn": 0,
                                                                  "tp": 6}}}}}
    meta = {"config_hash": chash, "seed": 42, "device": "cpu", "finished_at": "2026-12-25T10:00:00",
            "fit": {"memory_bank_size": 1000, "memory_bank_mb": 6.0},
            "timing_s": {"fit_total": fit, "feature_extraction": 10.0, "coreset": fit - 10,
                         "test_inference_total": infer_total, "test_inference_per_image_mean": infer_total / n_test},
            "memory_mb": {"process_peak_rss_end": 2000.0},
            "data": {"n_train": 50, "n_test": n_test},
            "runtime": {"torch_num_threads": 10, "coreset_impl": "chunked_exact", "cuda_initialized": False},
            "resources": {"overall": {"system_ram_available_min_mb": 1500.0}}}
    (d / "metrics.json").write_text(json.dumps(metrics))
    (d / "metadata.json").write_text(json.dumps(meta))
    pd.DataFrame({"filename": ["a.png", "b.png"], "label": [0, 1], "score": [1.0, 2.0],
                  "defect_type": ["good", "crack"]}).to_csv(d / "per_image.csv", index=False)
    if marker:
        (d / "COMPLETE.json").write_text(json.dumps({"config_hash": marker_hash or chash,
                                                     "finished_at": "2026-12-25T10:00:00"}))
    return d


def load(root, cats, running=(), exp="exp", bench="mvtec_ad1"):
    return er.load_experiment(root / exp, bench, cats, running, checkpoint_root=root / "ckpt",
                              logs_dir=root / "logs")


# ------------------------------------------------------------------ CSV / JSON parsing
def test_csv_parsing(tmp_path):
    good = tmp_path / "s.csv"
    good.write_text("category,image_auroc,pixel_auroc\nbottle,1.0,0.98\n")
    df, err = dl.read_csv(good, required=("category", "image_auroc"))
    assert err is None and df.loc[0, "image_auroc"] == 1.0
    assert dl.read_csv(tmp_path / "missing.csv")[1].startswith("missing")
    (tmp_path / "empty.csv").write_text("")
    assert "empty" in dl.read_csv(tmp_path / "empty.csv")[1]
    df, err = dl.read_csv(good, required=("nope",))
    assert df is None and "missing columns" in err
    (tmp_path / "bad.csv").write_text('a,b\n"unterminated,1\n')
    df, err = dl.read_csv(tmp_path / "bad.csv")
    assert (df is None) == (err is not None)          # never raises


def test_json_and_jsonl_are_fault_tolerant(tmp_path):
    (tmp_path / "x.json").write_text("{not json")
    v, err = dl.read_json(tmp_path / "x.json")
    assert v is None and err
    (tmp_path / "e.jsonl").write_text('{"a": 1}\nbroken\n\n{"a": 2}\n')
    rows, errs = dl.read_jsonl(tmp_path / "e.jsonl")
    assert [r["a"] for r in rows] == [1, 2] and len(errs) == 1


def test_paths_outside_allowed_roots_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "allowed_roots", lambda: [config.PROJECT_ROOT])
    with pytest.raises(PermissionError):
        config.safe_path(tmp_path / "anything.txt")
    v, err = dl.read_json(tmp_path / "anything.json")
    assert v is None and "PermissionError" in err
    assert config.safe_path("configs/dataset.yaml").is_relative_to(config.PROJECT_ROOT)


# ------------------------------------------------------------------ status detection
def test_status_detection_all_states(tmp_path):
    make_category(tmp_path, cat="done")
    make_category(tmp_path, cat="nomarker", marker=False)                    # pilot without marker
    bad = make_category(tmp_path, cat="corrupt")
    (bad / "metrics.json").write_text("{broken")
    make_category(tmp_path, cat="mismatch", marker_hash="ffffffffffffffff")
    (tmp_path / "exp" / "mvtec_ad1" / "partial").mkdir()                       # folder only
    events = [{"category": "started", "event": "start", "time": "t0"},
              {"category": "boom", "event": "start", "time": "t1"},
              {"category": "boom", "event": "failed", "time": "t2"}]
    (tmp_path / "exp" / "run_status.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    cats = ["done", "nomarker", "corrupt", "mismatch", "partial", "started", "boom", "live", "todo"]
    d = load(tmp_path, cats, running=["live"])
    st = dict(zip(d.records["category"], d.records["status"]))
    assert st == {"done": er.COMPLETED, "nomarker": er.UNVERIFIED, "corrupt": er.FAILED,
                  "mismatch": er.FAILED, "partial": er.INTERRUPTED, "started": er.INTERRUPTED,
                  "boom": er.FAILED, "live": er.RUNNING, "todo": er.PENDING}


def test_directory_alone_is_not_completion(tmp_path):
    (tmp_path / "exp" / "mvtec_ad1" / "bottle").mkdir(parents=True)
    d = load(tmp_path, ["bottle"])
    assert d.records.loc[0, "status"] != er.COMPLETED
    assert er.completed(d.records).empty


def test_completed_category_detection_and_archives(tmp_path):
    make_category(tmp_path, cat="bottle")
    make_category(tmp_path, cat="cable")
    arch = tmp_path / "exp" / "mvtec_ad1" / "bottle__archived_20261225-110807"
    arch.mkdir()
    (arch / "metrics.json").write_text("{}")
    d = load(tmp_path, ["bottle", "cable", "capsule"])
    assert er.completed(d.records)["category"].tolist() == ["bottle", "cable"]
    assert "bottle__archived_20261225-110807" not in d.records["category"].tolist()
    assert d.archived.loc[0, "category"] == "bottle" and not d.archived.loc[0, "has_marker"]


def test_running_overrides_partial_but_not_completed(tmp_path):
    make_category(tmp_path, cat="bottle")
    (tmp_path / "exp" / "mvtec_ad1" / "cable").mkdir()
    d = load(tmp_path, ["bottle", "cable"], running=["bottle", "cable"])
    st = dict(zip(d.records["category"], d.records["status"]))
    assert st == {"bottle": er.COMPLETED, "cable": er.RUNNING}


# ------------------------------------------------------------------ aggregation
def test_metric_aggregation_uses_completed_only(tmp_path):
    make_category(tmp_path, cat="a", image_auroc=1.0, pixel=0.98, aupro=0.90, n_test=10, infer_total=10, fit=100)
    make_category(tmp_path, cat="b", image_auroc=0.9, pixel=0.96, aupro=0.80, n_test=30, infer_total=15, fit=300)
    make_category(tmp_path, cat="pilot", marker=False, image_auroc=0.1)        # must not count
    d = load(tmp_path, ["a", "b", "pilot", "c"])
    agg = M.aggregate(d.records, 4)
    assert agg["completed"] == 2 and agg["pending"] == 2
    assert agg["mean_image_auroc"] == pytest.approx(0.95)
    assert agg["mean_pixel_auroc"] == pytest.approx(0.97)
    assert agg["mean_aupro"] == pytest.approx(0.85) and agg["aupro_limit"] == "aupro@0.3"
    assert agg["total_test_images"] == 40 and agg["total_fit_s"] == 400
    assert agg["mean_infer_s_per_image"] == pytest.approx(25 / 40)          # image-weighted
    assert agg["config_hashes"] == [HASH] and not agg["warnings"]


def test_no_completed_means_no_numbers(tmp_path):
    d = load(tmp_path, ["a", "b"])
    agg = M.aggregate(d.records, 2)
    assert agg["completed"] == 0 and agg["mean_image_auroc"] is None and agg["total_fit_s"] is None


def test_missing_metrics_stay_missing(tmp_path):
    make_category(tmp_path, cat="a", drop_pixel=True)
    make_category(tmp_path, cat="b", pixel=0.9)
    d = load(tmp_path, ["a", "b"])
    a = d.records.set_index("category").loc["a"]
    assert pd.isna(a["pixel_auroc"]) and pd.isna(a["aupro"])
    agg = M.aggregate(d.records, 2)
    assert agg["mean_pixel_auroc"] == pytest.approx(0.9) and agg["n_with_pixel_auroc"] == 1


def test_mixed_aupro_limits_are_not_averaged(tmp_path):
    make_category(tmp_path, cat="a", limit=0.3)
    make_category(tmp_path, cat="b", limit=0.05)
    agg = M.aggregate(load(tmp_path, ["a", "b"]).records, 2)
    assert agg["mean_aupro"] is None and agg["warnings"]


def test_breakdown_tables_flag_low_support(tmp_path):
    met = json.loads((make_category(tmp_path) / "metrics.json").read_text())
    g = M.group_table(met).set_index("group")
    assert set(g.index) == {"crack", "hole"} and g.loc["crack", "low_support"] and not g.loc["hole", "low_support"]
    s = M.region_size_table(met).set_index("size")
    assert s.loc["small", "n_regions"] == 3 and s.loc["small", "low_support"] and not s.loc["medium", "low_support"]
    c = M.confusion_table(met)
    assert c.loc[0, "threshold_rule"] == "oracle_f1_test" and c.loc[0, "fp"] == 1


# ------------------------------------------------------------------ checkpoints, fingerprint, logs
def test_missing_checkpoint_and_logs(tmp_path):
    make_category(tmp_path, cat="a")
    make_category(tmp_path, cat="b")
    ck = tmp_path / "ckpt" / "exp" / "mvtec_ad1"
    ck.mkdir(parents=True)
    (ck / "a.pt").write_bytes(b"x")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "ad1_a.log").write_text("hello\rprogress 100%\n")
    r = load(tmp_path, ["a", "b"]).records.set_index("category")
    assert r.loc["a", "checkpoint_exists"] and not r.loc["b", "checkpoint_exists"]
    assert r.loc["a", "log_path"].endswith("ad1_a.log") and pd.isna(r.loc["b", "log_path"])
    txt, _ = dl.read_text_tail(r.loc["a", "log_path"])
    assert txt == "progress 100%"                                              # tqdm \r collapsed


def test_config_fingerprint_extraction(tmp_path):
    make_category(tmp_path, cat="a", chash="abc123abc123abcd")
    r = load(tmp_path, ["a"]).records.iloc[0]
    assert r["config_hash"] == "abc123abc123abcd" == r["marker_hash"]
    assert r["seed"] == 42 and r["coreset_impl"] == "chunked_exact" and not bool(r["cuda_initialized"])


def test_signature_changes_when_a_category_completes(tmp_path):
    make_category(tmp_path, cat="a")
    d = make_category(tmp_path, cat="b", marker=False)
    s1 = er.experiment_signature(tmp_path / "exp", "mvtec_ad1", tmp_path / "logs")
    (d / "COMPLETE.json").write_text(json.dumps({"config_hash": HASH}))
    s2 = er.experiment_signature(tmp_path / "exp", "mvtec_ad1", tmp_path / "logs")
    assert s1 != s2
    assert load(tmp_path, ["a", "b"]).records["status"].tolist() == [er.COMPLETED, er.COMPLETED]


def test_reading_never_modifies_files(tmp_path):
    d = make_category(tmp_path, cat="a")
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in d.rglob("*") if p.is_file()}
    load(tmp_path, ["a"])
    er.category_files(str(d))
    after = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in d.rglob("*") if p.is_file()}
    assert before == after


# ------------------------------------------------------------------ resource logs / processes
def test_resource_log_parsing_and_gaps(tmp_path):
    p = tmp_path / "r.csv"
    rows = [(0, 4000, 100, 50, 10), (2, 3000, 110, 90, 1500), (4, 2500, 120, 95, 2200),
            (900, 2600, 120, 80, 2100), (902, 4100, 100, 20, 400)]
    pd.DataFrame(rows, columns=rr.WATCHDOG_COLUMNS).to_csv(p, index=False)
    df, s = rr.parse_watchdog_csv(p)
    assert len(df) == 5 and s["min_avail_mb"] == 2500 and s["peak_child_rss_mb"] == 2200
    assert s["max_swap_used_mb"] == 120 and len(s["gaps"]) == 1 and s["total_gap_s"] == pytest.approx(896)
    (tmp_path / "bad.csv").write_text("foo,bar\n1,2\n")
    df, s = rr.parse_watchdog_csv(tmp_path / "bad.csv")
    assert df is None and "missing columns" in s["error"]


def test_runner_command_line_parsing():
    argv = ["python.exe", "scripts/run_patchcore.py", "--experiment", "configs/experiments/ad1_patchcore_256.yaml",
            "--runtime", "configs/runtime/cpu_local.yaml", "--categories", "pill", "screw", "--no-progress"]
    a = rr.parse_runner_args(argv)
    assert a == {"experiment": "configs/experiments/ad1_patchcore_256.yaml", "categories": ["pill", "screw"],
                 "debug": False}
    assert rr.parse_runner_args(argv + ["--max-images", "8"])["debug"] is True
    assert rr.experiment_name_from_config(a["experiment"]) == "ad1_patchcore_256"


def test_running_categories_ignores_debug_and_other_experiments():
    mk = lambda **k: rr.ExperimentProcess(pid=1, kind=k.get("kind", "runner"), experiment_config=None,  # noqa: E731
                                          experiment_name=k.get("exp", "e"), categories=k.get("cats", []),
                                          debug=k.get("debug", False), started=0, elapsed_s=0, rss_mb=0,
                                          cpu_pct=None, cmdline="")
    procs = [mk(cats=["pill"]), mk(cats=["screw"], debug=True), mk(cats=["tile"], exp="other"),
             mk(cats=["wood"], kind="watchdog")]
    assert rr.running_categories(procs, "e", ["pill", "screw", "tile", "wood"]) == ["pill"]
    assert rr.running_categories([mk(cats=[])], "e", ["a", "b"]) == ["a", "b"]


# ------------------------------------------------------------------ AD2 private-test exclusion
def test_ad2_private_test_excluded_from_evaluation():
    from src.data.base import CategoryIndex, MaskStatus, SampleRecord

    from dashboard.services import dataset_reader as dr

    def rec(split, label, mask):
        return SampleRecord("mvtec_ad2", "can", split, Path(f"can/{split}/x.png"), "000_regular.png", "000",
                            label, None if label is None else ("good" if label == 0 else "bad"), None, mask,
                            "regular")
    recs = [rec("test_public", 0, MaskStatus.NOT_APPLICABLE), rec("test_public", 1, MaskStatus.PRESENT),
            rec("test_private", None, MaskStatus.WITHHELD), rec("test_private_mixed", None, MaskStatus.WITHHELD)]
    ev = dr.evaluable(recs)
    assert [r.split for r in ev] == ["test_public", "test_public"]
    rows = {r["split"]: r for r in dr.split_rows(CategoryIndex("mvtec_ad2", "can", Path("."), recs))}
    assert rows["test_private"]["private"] and not rows["test_private"]["evaluable_locally"]
    assert rows["test_private"]["n_unlabeled"] == 1 and rows["test_private"]["n_normal"] == 0
    assert rows["test_private"]["masks_withheld"] == 1
    assert rows["test_public"]["evaluable_locally"] and not rows["test_public"]["private"]


# ------------------------------------------------------------------ module status
def test_module_status_detection(tmp_path):
    (tmp_path / "impl.py").write_text('"""Real module."""\n\ndef f(x):\n    return x + 1\n')
    (tmp_path / "ph.py").write_text('"""Thing. STATUS: placeholder — not implemented."""\n', encoding="utf-8")
    (tmp_path / "stub.py").write_text('"""Interface."""\n\nclass A:\n    def fit(self):\n'
                                      '        raise NotImplementedError\n')
    (tmp_path / "undef.py").write_text('"""X — NOT a defined method yet. RESEARCH DEFINITION MISSING."""\n'
                                       'class A:\n    def f(self):\n        raise NotImplementedError\n',
                                       encoding="utf-8")
    st = {n: ps.module_status(n, f"{n}.py", tmp_path) for n in ("impl", "ph", "stub", "undef", "gone")}
    assert st["impl"].implemented and st["impl"].status == "Implemented"
    assert not st["ph"].implemented and st["ph"].status == "Planned (placeholder)"
    assert not st["stub"].implemented
    assert st["undef"].status == "Not defined"
    assert st["gone"].status == "Missing"


def test_real_project_qars_and_pcv_are_not_reported_as_implemented():
    st = {m.name: m for m in ps.all_module_status()}
    assert st["PatchCore baseline"].implemented
    for n in ps.QARS_MODULES + ps.PCV_MODULES:
        if not st[n].implemented:
            continue
        # if someone implements a module later this test simply follows the source tree
        assert "placeholder" not in (st[n].docstring or "").lower()


# ------------------------------------------------------------------ SVG diagrams
def test_diagram_nodes_share_one_size_and_text_fits():
    import re

    from dashboard.components import diagrams as D

    nodes = [dict(id="a", label="Input image", sub="short", col=0, row=0, state="data"),
             dict(id="b", label="A considerably longer label that must wrap", sub="x " * 60, col=1, row=0),
             dict(id="c", label="Undefined block", col=1, row=1, state="undefined")]
    markup, used = D.svg(nodes, [("a", "b"), dict(src="b", dst="c", label="edge label")])
    rects = re.findall(r"<rect x='[\d.]+' y='[\d.]+' width='(\d+)' height='(\d+)' rx='3' fill=", markup)
    assert len(rects) == 3 and len(set(rects)) == 1                      # identical node dimensions
    lab_chars = int((196 - 20) / D.LABEL_CW)
    sub_chars = int((196 - 18) / D.SUB_CW)
    assert all(len(line) <= lab_chars for line in D._wrap(nodes[1]["label"], lab_chars))
    assert all(len(line) <= sub_chars for line in D._wrap(nodes[1]["sub"], sub_chars))
    assert used == {"data", "implemented", "undefined"}
    assert markup.count("marker-end=") == 2


def test_edge_labels_widen_the_canvas_instead_of_clipping():
    import re

    from dashboard.components import diagrams as D

    nodes = [dict(id="a", label="A", col=0, row=0), dict(id="b", label="B", col=0, row=1)]
    markup, _ = D.svg(nodes, [dict(src="a", dst="b", label="a rather long edge label on the right")])
    vb_w = float(re.search(r"viewBox='0 0 ([\d.]+) ", markup).group(1))
    plate = re.search(r"<rect x='([\d.]+)' y='[\d.-]+' width='([\d.]+)' height='17'", markup)
    assert float(plate.group(1)) + float(plate.group(2)) <= vb_w


def test_all_research_diagrams_render_and_label_proposals(monkeypatch):
    from dashboard.components import research_diagrams as R

    captured = []
    monkeypatch.setattr("dashboard.components.diagrams.st.markdown", lambda html, **kw: captured.append(html))
    R.patchcore((256, 256), (32, 32), 1536, 0.1, 9, 4)
    R.qars(8, ["gaussian_noise"], "weighted_sum", [0.05])
    R.pcv()
    R.workflow()
    R.dataset_pipeline()
    assert len(captured) == 5 and all("<svg" in h for h in captured)
    assert "Implemented" in captured[0] and "256×256" in captured[0] and "k = 9" in captured[0]
    assert "Proposed" in captured[1] and "uncalibrated" in captured[1]
    assert "UNDEFINED" in captured[2] and "Proposed" in captured[2]
    assert "Excluded from evaluation" in captured[4]
