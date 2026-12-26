"""Aggregation and breakdown helpers. Aggregates use Completed rows only; nothing is imputed."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from dashboard import config
from dashboard.services.data_loader import get_nested
from dashboard.services.experiment_reader import COMPLETED, STATUSES, aupro_key, primary_pixel

METRIC_LABELS = {
    "image_auroc": "Image AUROC",
    "pixel_auroc": "Pixel AUROC",
    "aupro": "AUPRO",
    "fit_s": "Training (fit) time [s]",
    "coreset_s": "Coreset time [s]",
    "feature_extraction_s": "Feature extraction [s]",
    "infer_s_per_image": "Inference [s / image]",
    "knn_s_per_image": "kNN search [s / image]",
    "memory_bank_size": "Memory bank [entries]",
    "peak_rss_mb": "Peak RAM [MB]",
    "min_avail_ram_mb": "Min free system RAM [MB]",
}
PERFORMANCE_METRICS = ("image_auroc", "pixel_auroc", "aupro")
RESOURCE_METRICS = ("fit_s", "coreset_s", "infer_s_per_image", "knn_s_per_image", "memory_bank_size", "peak_rss_mb")


def _mean(s: pd.Series) -> Optional[float]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(s.mean()) if len(s) else None


def _sum(s: pd.Series) -> Optional[float]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(s.sum()) if len(s) else None


def status_counts(df: pd.DataFrame) -> dict[str, int]:
    counts = {s: 0 for s in STATUSES}
    if df is not None and not df.empty:
        for s, n in df["status"].value_counts().items():
            counts[s] = int(n)
    return counts


def aggregate(df: pd.DataFrame, total_categories: Optional[int] = None) -> dict:
    """KPIs over Completed rows only. Missing metrics stay missing (None), never zero."""
    counts = status_counts(df)
    done = df[df["status"] == COMPLETED] if df is not None and not df.empty else pd.DataFrame()
    total = total_categories if total_categories is not None else (0 if df is None else len(df))
    out = {
        "total_categories": total,
        "completed": counts[COMPLETED],
        "pending": max(total - counts[COMPLETED], 0),
        "status_counts": counts,
        "mean_image_auroc": None, "mean_pixel_auroc": None, "mean_aupro": None, "aupro_limit": None,
        "n_with_image_auroc": 0, "n_with_pixel_auroc": 0, "n_with_aupro": 0,
        "total_test_images": None, "total_fit_s": None, "mean_infer_s_per_image": None,
        "warnings": [],
    }
    if done.empty:
        return out
    for col, key in (("image_auroc", "mean_image_auroc"), ("pixel_auroc", "mean_pixel_auroc")):
        if col in done:
            out[key] = _mean(done[col])
            out[f"n_with_{col}"] = int(pd.to_numeric(done[col], errors="coerce").notna().sum())
    if "aupro" in done:
        limits = set(done["aupro_limit"].dropna()) if "aupro_limit" in done else set()
        if len(limits) > 1:
            out["warnings"].append(f"AUPRO integration limits differ across categories {sorted(limits)}; "
                                   "no mean is reported")
        else:
            out["mean_aupro"] = _mean(done["aupro"])
            out["aupro_limit"] = next(iter(limits), None)
            out["n_with_aupro"] = int(pd.to_numeric(done["aupro"], errors="coerce").notna().sum())
    if "n_test" in done:
        out["total_test_images"] = _sum(done["n_test"])
    if "fit_s" in done:
        out["total_fit_s"] = _sum(done["fit_s"])
    if {"test_inference_total_s", "n_test"} <= set(done.columns):
        both = done[["test_inference_total_s", "n_test"]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(both) and both["n_test"].sum() > 0:
            out["mean_infer_s_per_image"] = float(both["test_inference_total_s"].sum() / both["n_test"].sum())
    hashes = set(done["config_hash"].dropna()) if "config_hash" in done else set()
    if len(hashes) > 1:
        out["warnings"].append(f"completed categories have different config fingerprints: {sorted(hashes)}")
    out["config_hashes"] = sorted(hashes)
    return out


def group_table(metrics: dict, low: int = config.LOW_SUPPORT_THRESHOLD) -> pd.DataFrame:
    """Image AUROC per defect type (AD1) or per condition (AD2) from metrics.json['image']."""
    rows = []
    for key, v in (get_nested(metrics, "image", default={}) or {}).items():
        if key == "all" or "=" not in key or not isinstance(v, dict):
            continue
        field, _, group = key.partition("=")
        n_anom = v.get("n_anomalous")
        rows.append({"group_field": field, "group": group, "image_auroc": v.get("image_auroc"),
                     "n_normal": v.get("n_normal"), "n_anomalous": n_anom,
                     "low_support": n_anom is not None and n_anom < low})
    return pd.DataFrame(rows, columns=["group_field", "group", "image_auroc", "n_normal", "n_anomalous",
                                       "low_support"])


def region_size_table(metrics: dict, low: int = config.LOW_SUPPORT_THRESHOLD) -> pd.DataFrame:
    """AUPRO by defect-region size (small / medium / large) with region counts."""
    key = aupro_key(metrics)
    sizes = primary_pixel(metrics).get(f"{key}".replace("aupro@", "aupro_by_region_size@"), {}) if key else {}
    rows = []
    for size in ("small", "medium", "large"):
        v = sizes.get(size) if isinstance(sizes, dict) else None
        if not isinstance(v, dict):
            continue
        rng = v.get("area_range_px") or [None, None]
        rows.append({"size": size, "aupro": v.get("aupro"), "n_regions": v.get("n_regions"),
                     "area_min_px": rng[0], "area_max_px": rng[1] if len(rng) > 1 else None,
                     "low_support": (v.get("n_regions") or 0) < low})
    return pd.DataFrame(rows, columns=["size", "aupro", "n_regions", "area_min_px", "area_max_px", "low_support"])


def confusion_table(metrics: dict) -> pd.DataFrame:
    """Image-level confusion at the stored thresholds. 'oracle_f1_test' is chosen on test labels."""
    rows = []
    for thr_name, groups in (get_nested(metrics, "confusion", "image", default={}) or {}).items():
        for group, v in (groups or {}).items():
            if isinstance(v, dict):
                rows.append({"threshold_rule": thr_name, "group": group, **{k: v.get(k) for k in
                             ("threshold", "tn", "fp", "fn", "tp", "tpr", "fpr", "precision", "f1")}})
    return pd.DataFrame(rows)


def heatmap_frame(done: pd.DataFrame, metrics=PERFORMANCE_METRICS) -> pd.DataFrame:
    cols = [m for m in metrics if m in done.columns]
    return done.set_index("category")[cols].apply(pd.to_numeric, errors="coerce")


def correlation(done: pd.DataFrame, x: str, y: str) -> Optional[float]:
    if done is None or len(done) < 3 or x not in done or y not in done:
        return None
    a = done[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(a) < 3 or a[x].std() == 0 or a[y].std() == 0:
        return None
    return float(np.corrcoef(a[x], a[y])[0, 1])
