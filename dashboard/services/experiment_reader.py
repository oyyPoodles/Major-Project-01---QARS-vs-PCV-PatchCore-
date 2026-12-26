"""Read PatchCore experiment outputs written by scripts/run_patchcore.py (read-only).

Layout (see docs/cpu_execution.md and scripts/run_patchcore.py):
    results/patchcore/<experiment>/{summary.csv, run_status.jsonl, failures.jsonl, run.log}
    results/patchcore/<experiment>/<benchmark>/<category>/
        COMPLETE.json  metadata.json  metrics.json  per_image.csv  config_resolved.yaml  figures/
    checkpoints/patchcore/<experiment>/<benchmark>/<category>.pt
    results/logs/<ad1|ad2>_<category>.log  and  <ad1|ad2>_<category>_resources.csv

Status rules (a directory existing is never enough):
    Completed   COMPLETE.json, metadata.json and metrics.json all present and parseable.
    Running     a live run_patchcore.py process targets this experiment/category.
    Failed      last run_status event is "failed", or the marker exists but results are corrupt.
    Unverified  result files present but no COMPLETE.json and no run record (e.g. pre-marker pilot).
    Interrupted a run started (event or partial folder) but never completed and is not running.
    Pending     nothing exists for the category.
Only Completed rows contribute to aggregates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from dashboard import config
from dashboard.services.data_loader import get_nested, read_csv, read_json, read_jsonl

COMPLETED, RUNNING, FAILED, UNVERIFIED, INTERRUPTED, PENDING = (
    "Completed", "Running", "Failed", "Unverified", "Interrupted", "Pending")
STATUSES = (COMPLETED, RUNNING, FAILED, UNVERIFIED, INTERRUPTED, PENDING)

BENCH_SHORT = {"mvtec_ad1": "ad1", "mvtec_ad2": "ad2"}

SUMMARY_COLUMNS = ("category", "image_auroc", "pixel_auroc")


@dataclass
class ExperimentInfo:
    name: str
    path: Path
    benchmarks: list[str]
    is_smoke: bool


@dataclass
class ExperimentData:
    name: str
    path: Path
    benchmark: str
    records: pd.DataFrame
    archived: pd.DataFrame
    events: list[dict]
    errors: list[str] = field(default_factory=list)


def is_smoke_name(name: str) -> bool:
    return any(m in name.upper() for m in config.SMOKE_MARKERS)


def list_experiments(root: Path = config.PATCHCORE_RESULTS, include_smoke: bool = False) -> list[ExperimentInfo]:
    out: list[ExperimentInfo] = []
    if not root.is_dir():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        smoke = is_smoke_name(d.name)
        if smoke and not include_smoke:
            continue
        benches = sorted(b.name for b in d.iterdir() if b.is_dir() and b.name in BENCH_SHORT)
        out.append(ExperimentInfo(d.name, d, benches, smoke))
    return out


def _i(x: Any) -> Optional[int]:
    v = _f(x)
    return None if v is None else int(v)


def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def last_events(events: Iterable[dict]) -> dict[str, dict]:
    """Last run_status event per category, plus the last 'start' event (key '<cat>#start')."""
    out: dict[str, dict] = {}
    for ev in events:
        cat = ev.get("category")
        if not cat:
            continue
        out[cat] = ev
        if ev.get("event") == "start":
            out[f"{cat}#start"] = ev
    return out


def aupro_key(metrics: dict) -> Optional[str]:
    lims = metrics.get("aupro_fpr_limits") if isinstance(metrics, dict) else None
    if not lims:
        return None
    lim = lims[0]
    return f"aupro@{lim:g}" if isinstance(lim, (int, float)) else f"aupro@{lim}"


def primary_pixel(metrics: dict) -> dict:
    mode = metrics.get("primary_map_mode") or "resize"
    return get_nested(metrics, "pixel", mode, "all", default={}) or {}


def category_status(cat_dir: Path, last_event: Optional[dict], running: bool) -> tuple[str, str]:
    """Return (status, reason) for one category directory. See module docstring."""
    marker = cat_dir / "COMPLETE.json"
    has_dir = cat_dir.is_dir()
    if has_dir and marker.is_file():
        m, err = read_json(marker)
        meta, err2 = read_json(cat_dir / "metadata.json")
        met, err3 = read_json(cat_dir / "metrics.json")
        problems = [e for e in (err, err2, err3) if e]
        if not problems and isinstance(m, dict) and isinstance(meta, dict) and isinstance(met, dict):
            if m.get("config_hash") and meta.get("config_hash") and m["config_hash"] != meta["config_hash"]:
                return FAILED, "completion marker and metadata disagree on the config fingerprint"
            return COMPLETED, f"completion marker written {m.get('finished_at', '?')}"
        return FAILED, "completion marker present but results unreadable: " + "; ".join(problems or ["bad JSON"])
    if running:
        return RUNNING, "live run_patchcore.py process targets this category"
    ev = (last_event or {}).get("event")
    if ev == "failed":
        return FAILED, f"run_status.jsonl: failed at {last_event.get('time', '?')}"
    if ev == "start":
        return INTERRUPTED, f"started {last_event.get('time', '?')}, no completion and no live process"
    if has_dir:
        if (cat_dir / "metrics.json").is_file():
            return UNVERIFIED, "results present but no COMPLETE.json (pre-marker or unfinished run); excluded"
        return INTERRUPTED, "partial output folder without completion marker"
    return PENDING, "not run yet"


def find_logs(benchmark: str, category: str, logs_dir: Path = config.LOGS_DIR) -> tuple[Optional[Path], Optional[Path]]:
    short = BENCH_SHORT.get(benchmark, benchmark)
    log, res = logs_dir / f"{short}_{category}.log", logs_dir / f"{short}_{category}_resources.csv"
    return (log if log.is_file() else None), (res if res.is_file() else None)


def load_category(exp_dir: Path, benchmark: str, category: str, last_event: Optional[dict] = None,
                  start_event: Optional[dict] = None, running: bool = False,
                  checkpoint_root: Path = config.CHECKPOINTS_DIR, logs_dir: Path = config.LOGS_DIR) -> dict:
    cat_dir = exp_dir / benchmark / category
    status, reason = category_status(cat_dir, last_event, running)
    ckpt = checkpoint_root / exp_dir.name / benchmark / f"{category}.pt"
    log, res = find_logs(benchmark, category, logs_dir)
    rec: dict[str, Any] = {
        "experiment": exp_dir.name, "benchmark": benchmark, "category": category,
        "status": status, "reason": reason, "result_dir": str(cat_dir) if cat_dir.is_dir() else None,
        "checkpoint": str(ckpt), "checkpoint_exists": ckpt.is_file(),
        "log_path": str(log) if log else None, "resource_log_path": str(res) if res else None,
        "started_at": (start_event or {}).get("time"), "finished_at": None,
    }
    if status not in (COMPLETED, UNVERIFIED):
        return rec
    meta, _ = read_json(cat_dir / "metadata.json")
    met, _ = read_json(cat_dir / "metrics.json")
    marker, _ = read_json(cat_dir / "COMPLETE.json")
    meta, met, marker = meta or {}, met or {}, marker or {}
    pix = primary_pixel(met)
    key = aupro_key(met)
    res_overall = get_nested(meta, "resources", "overall", default={}) or {}
    rec.update({
        "config_hash": meta.get("config_hash"),
        "marker_hash": marker.get("config_hash"),
        "finished_at": marker.get("finished_at") or meta.get("finished_at"),
        "image_auroc": _f(get_nested(met, "image", "all", "image_auroc")),
        "pixel_auroc": _f(pix.get("pixel_auroc")),
        "aupro_limit": key,
        "aupro": _f(pix.get(key)) if key else None,
        "n_regions": _i(pix.get("n_regions")),
        "memory_bank_size": _i(get_nested(meta, "fit", "memory_bank_size")),
        "memory_bank_mb": _f(get_nested(meta, "fit", "memory_bank_mb")),
        "fit_s": _f(get_nested(meta, "timing_s", "fit_total")),
        "feature_extraction_s": _f(get_nested(meta, "timing_s", "feature_extraction")),
        "coreset_s": _f(get_nested(meta, "timing_s", "coreset")),
        "test_inference_total_s": _f(get_nested(meta, "timing_s", "test_inference_total")),
        "infer_s_per_image": _f(get_nested(meta, "timing_s", "test_inference_per_image_mean")),
        "knn_s_per_image": _f(get_nested(meta, "timing_s", "test_knn_search_per_image_mean")),
        "peak_rss_mb": _f(get_nested(meta, "memory_mb", "process_peak_rss_end")),
        "min_avail_ram_mb": _f(res_overall.get("system_ram_available_min_mb")),
        "process_cpu_mean_pct": _f(res_overall.get("process_cpu_mean_pct")),
        "n_train": _i(get_nested(meta, "data", "n_train")),
        "n_test": _i(get_nested(meta, "data", "n_test")),
        "n_test_normal": _i(get_nested(met, "image", "all", "n_normal")),
        "n_test_anomalous": _i(get_nested(met, "image", "all", "n_anomalous")),
        "seed": _i(meta.get("seed")),
        "device": meta.get("device"),
        "torch_threads": _i(get_nested(meta, "runtime", "torch_num_threads")),
        "coreset_impl": get_nested(meta, "runtime", "coreset_impl"),
        "cuda_initialized": get_nested(meta, "runtime", "cuda_initialized"),
        "backbone": get_nested(meta, "model", "backbone"),
        "input_size": str(get_nested(meta, "input", "size_hw")),
    })
    return rec


def list_archived(bench_dir: Path) -> pd.DataFrame:
    rows = []
    if bench_dir.is_dir():
        for d in sorted(bench_dir.iterdir()):
            if d.is_dir() and config.ARCHIVE_MARKER in d.name:
                base, _, ts = d.name.partition(config.ARCHIVE_MARKER)
                rows.append({"folder": d.name, "category": base, "archived_at": ts,
                             "has_metrics": (d / "metrics.json").is_file(),
                             "has_marker": (d / "COMPLETE.json").is_file()})
    return pd.DataFrame(rows, columns=["folder", "category", "archived_at", "has_metrics", "has_marker"])


def load_experiment(exp_dir: Path, benchmark: str, categories: list[str],
                    running_categories: Iterable[str] = (),
                    checkpoint_root: Path = config.CHECKPOINTS_DIR,
                    logs_dir: Path = config.LOGS_DIR) -> ExperimentData:
    """One row per manifest category (plus any extra category folders found on disk)."""
    events, errors = read_jsonl(exp_dir / "run_status.jsonl")
    le = last_events(events)
    running = set(running_categories)
    bench_dir = exp_dir / benchmark
    on_disk = []
    if bench_dir.is_dir():
        on_disk = [d.name for d in bench_dir.iterdir() if d.is_dir() and config.ARCHIVE_MARKER not in d.name]
    cats = list(categories) + sorted(c for c in on_disk if c not in categories)
    rows = [load_category(exp_dir, benchmark, c, le.get(c), le.get(f"{c}#start"), c in running,
                          checkpoint_root, logs_dir) for c in cats]
    df = pd.DataFrame(rows)
    return ExperimentData(exp_dir.name, exp_dir, benchmark, df, list_archived(bench_dir), events, errors)


def experiment_signature(exp_dir: Path, benchmark: str, logs_dir: Path = config.LOGS_DIR) -> tuple:
    """Cheap change detector (stat only): any new/updated marker, metrics, log or event changes it."""
    paths = [exp_dir / "run_status.jsonl", exp_dir / "summary.csv", exp_dir / "failures.jsonl"]
    bench_dir = exp_dir / benchmark
    if bench_dir.is_dir():
        for d in sorted(bench_dir.iterdir()):
            if d.is_dir():
                paths += [d, d / "COMPLETE.json", d / "metrics.json", d / "metadata.json"]
    if logs_dir.is_dir():
        paths += sorted(logs_dir.glob(f"{BENCH_SHORT.get(benchmark, benchmark)}_*"))
    from dashboard.services.data_loader import file_signature

    return file_signature(paths)


def completed(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or "status" not in df:
        return pd.DataFrame()
    return df[df["status"] == COMPLETED].copy()


def read_summary(exp_dir: Path) -> tuple[Optional[pd.DataFrame], Optional[str]]:
    """summary.csv as written by the runner (completed categories only, by construction)."""
    return read_csv(exp_dir / "summary.csv", required=SUMMARY_COLUMNS)


def category_files(result_dir: Optional[str]) -> dict:
    """Metrics, per-image table and figures of one category (read-only)."""
    out = {"metrics": None, "metadata": None, "per_image": None, "config": None, "figures": [], "errors": []}
    if not result_dir:
        return out
    d = Path(result_dir)
    out["metrics"], e1 = read_json(d / "metrics.json")
    out["metadata"], e2 = read_json(d / "metadata.json")
    out["per_image"], e3 = read_csv(d / "per_image.csv", required=("filename", "label", "score"))
    cfg_p = d / "config_resolved.yaml"
    out["config"] = cfg_p.read_text(encoding="utf-8") if cfg_p.is_file() else None
    fig_dir = d / "figures"
    out["figures"] = sorted(str(p) for p in fig_dir.glob("*.png")) if fig_dir.is_dir() else []
    out["errors"] = [e for e in (e1, e2, e3) if e]
    return out
