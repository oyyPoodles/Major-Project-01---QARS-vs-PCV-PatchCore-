"""Compare two PatchCore category result folders (e.g. a new run vs an earlier pilot).

Reports metric differences, memory-bank size, per-image score agreement, timings,
RAM and the settings that differ. Read-only on both folders.

    python scripts/compare_runs.py --a results/patchcore/ad1_patchcore_256/mvtec_ad1/bottle__archived_<ts> \
        --b results/patchcore/ad1_patchcore_256/mvtec_ad1/bottle --labels pilot cpu_local
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def load(d: Path) -> dict:
    return {"meta": json.loads((d / "metadata.json").read_text()),
            "metrics": json.loads((d / "metrics.json").read_text()),
            "per_image": pd.read_csv(d / "per_image.csv")}


def compare(a: dict, b: dict, labels=("a", "b")) -> dict:
    la, lb = labels
    ma, mb = _flat(a["metrics"]), _flat(b["metrics"])
    keys = sorted(set(ma) & set(mb))
    metric_rows = [{"metric": k, la: ma[k], lb: mb[k], "abs_diff": abs(ma[k] - mb[k])} for k in keys]
    pa, pb = a["per_image"].set_index("image_path"), b["per_image"].set_index("image_path")
    common = pa.index.intersection(pb.index)
    sa, sb = pa.loc[common, "score"].to_numpy(), pb.loc[common, "score"].to_numpy()
    rel = np.abs(sa - sb) / np.maximum(np.abs(sa), 1e-12)
    fa, fb = a["meta"]["fit"], b["meta"]["fit"]
    ta, tb = a["meta"]["timing_s"], b["meta"]["timing_s"]
    return {
        "labels": labels,
        "max_abs_metric_diff": max((r["abs_diff"] for r in metric_rows), default=0.0),
        "metrics": metric_rows,
        "per_image": {"n_common": int(len(common)), "n_a": int(len(pa)), "n_b": int(len(pb)),
                      "scores_bitwise_equal": bool(np.array_equal(sa, sb)),
                      "max_abs_score_diff": float(np.max(np.abs(sa - sb))) if len(common) else None,
                      "max_rel_score_diff": float(rel.max()) if len(common) else None},
        "memory_bank": {la: fa["memory_bank_size"], lb: fb["memory_bank_size"],
                        "candidates": [fa["n_candidates"], fb["n_candidates"]]},
        "timing_s": {k: {la: ta.get(k), lb: tb.get(k)} for k in
                     ("fit_total", "feature_extraction", "coreset", "test_inference_total",
                      "test_inference_per_image_mean", "test_knn_search_per_image_mean")},
        "memory_mb": {la: a["meta"]["memory_mb"].get("process_peak_rss_end"),
                      lb: b["meta"]["memory_mb"].get("process_peak_rss_end")},
        "settings": {k: {la: a["meta"].get(k) if k != "runtime" else a["meta"]["config_resolved"].get("runtime"),
                         lb: b["meta"].get(k) if k != "runtime" else b["meta"]["config_resolved"].get("runtime")}
                     for k in ("seed", "model", "input", "runtime")},
        "coreset_impl": {la: fa.get("extra", {}).get("coreset_impl", "anomalib (pre-Phase-7 default)"),
                         lb: fb.get("extra", {}).get("coreset_impl")},
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", type=Path, required=True)
    p.add_argument("--b", type=Path, required=True)
    p.add_argument("--labels", nargs=2, default=["a", "b"])
    p.add_argument("--output", type=Path, default=None, help="write the comparison JSON here")
    args = p.parse_args(argv)
    res = compare(load(args.a), load(args.b), tuple(args.labels))
    la, lb = args.labels
    print(f"per-image scores: {res['per_image']}")
    print(f"memory bank: {res['memory_bank']}; coreset impl: {res['coreset_impl']}")
    print(f"max |metric diff|: {res['max_abs_metric_diff']:.3g}")
    for r in res["metrics"]:
        if any(s in r["metric"] for s in ("image.all.image_auroc", "pixel.resize.all.pixel_auroc",
                                           "pixel.resize.all.aupro@", "aupro_by_region_size")) or r["abs_diff"] > 0:
            print(f"  {r['metric']:<60} {la}={r[la]:.6f} {lb}={r[lb]:.6f} diff={r['abs_diff']:.2e}")
    for k, v in res["timing_s"].items():
        print(f"  time {k:<34} {la}={v[la]} {lb}={v[lb]}")
    print(f"  peak RSS MB {res['memory_mb']}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
