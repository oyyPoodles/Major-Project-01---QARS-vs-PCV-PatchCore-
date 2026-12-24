"""Aggregate COMPLETED PatchCore benchmark results into per-benchmark tables.

Reads only category folders with a COMPLETE.json marker (smoke/debug runs live
under <results>/smoke/ and are never read). Benchmarks are kept separate.

    python scripts/aggregate_results.py
    python scripts/aggregate_results.py --results-root /content/drive/MyDrive/QARS/results

Writes <results>/patchcore/aggregate/{ad1_per_category.csv, ad2_per_category.csv,
consistency.json, aggregate.md}. A mean over categories is labelled with how many
categories it covers; a partial mean is never presented as the benchmark mean.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_registry import DEFAULT_CONFIG, DatasetRegistry  # noqa: E402

EXPERIMENTS = {
    "mvtec_ad1": ["ad1_patchcore_256"],
    "mvtec_ad2": ["ad2_patchcore_resize256", "ad2_patchcore_resize512", "ad2_patchcore_tile512"],
}


def collect(pc_root: Path, exp: str, bench: str) -> list[dict]:
    rows = []
    for marker in sorted((pc_root / exp / bench).glob("*/COMPLETE.json")):
        d = marker.parent
        meta = json.loads((d / "metadata.json").read_text())
        met = json.loads((d / "metrics.json").read_text())
        lim = met["aupro_fpr_limits"][0]
        for mode, groups in met["pixel"].items():
            px = groups["all"]
            row = {
                "experiment": exp, "category": d.name, "map_mode": mode,
                "primary_map_mode": mode == met["primary_map_mode"],
                "image_auroc": met["image"]["all"]["image_auroc"],
                "pixel_auroc": px["pixel_auroc"], f"aupro@{lim:g}": px[f"aupro@{lim:g}"],
                "memory_bank_size": meta["fit"]["memory_bank_size"],
                "effective_sampling_ratio": meta["fit"]["effective_sampling_ratio"],
                "max_candidate_patches": meta["model"].get("max_candidate_patches"),
                "fit_s": meta["timing_s"]["fit_total"],
                "fit_reused_checkpoint": bool(meta["timing_s"].get("fit_reused_checkpoint")),
                "infer_s_per_image": meta["timing_s"]["test_inference_per_image_mean"],
                "cuda_peak_inference_mb": meta["memory_mb"]["cuda_peak_inference"],
                "device": meta["device"],
                "gpu": (meta.get("environment") or {}).get("gpu_name"),
                "config_hash": meta.get("config_hash"),
            }
            if bench == "mvtec_ad2":
                for g in ("seen_lighting", "unseen_lighting"):
                    row[f"image_auroc_{g}"] = met["image"].get(g, {}).get("image_auroc")
                    row[f"aupro@{lim:g}_{g}"] = groups.get(g, {}).get(f"aupro@{lim:g}")
            rows.append(row)
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-root", type=Path,
                   default=Path(os.environ.get("QARS_RESULTS_ROOT", PROJECT_ROOT / "results")))
    args = p.parse_args(argv)
    pc_root = args.results_root / "patchcore"
    out = pc_root / "aggregate"
    out.mkdir(parents=True, exist_ok=True)
    registry = DatasetRegistry.from_config(DEFAULT_CONFIG)

    consistency, md = {}, ["# PatchCore benchmark aggregate (COMPLETED runs only)", ""]
    for bench, exps in EXPERIMENTS.items():
        rows = [r for e in exps for r in collect(pc_root, e, bench)]
        expected = registry.categories(bench)
        md += [f"## {bench}", ""]
        if not rows:
            md += ["No completed runs.", ""]
            continue
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{'ad1' if bench == 'mvtec_ad1' else 'ad2'}_per_category.csv", index=False)
        for exp, g in df[df["primary_map_mode"]].groupby("experiment", sort=False):
            done = sorted(g["category"])
            missing = [c for c in expected if c not in done]
            consistency[exp] = {
                "completed": done, "missing": missing,
                "config_hashes": sorted(g["config_hash"].dropna().unique()),
                "devices": sorted(g["device"].unique()), "gpus": sorted(g["gpu"].dropna().unique()),
                "consistent_config": g["config_hash"].nunique() == 1,
                "consistent_device": g["device"].nunique() == 1,
            }
            metric_cols = [c for c in g.columns if c.startswith(("image_auroc", "pixel_auroc", "aupro@"))]
            means = g[metric_cols].mean(numeric_only=True)
            label = "mean (all categories)" if not missing else f"PARTIAL mean over {len(done)}/{len(expected)}"
            md += [f"### {exp}", "", f"- completed: {len(done)}/{len(expected)}; missing: {missing or 'none'}",
                   f"- config hash(es): {consistency[exp]['config_hashes']}; device(s): "
                   f"{consistency[exp]['devices']} {consistency[exp]['gpus']}", "",
                   g[["category"] + metric_cols + ["memory_bank_size", "fit_s", "infer_s_per_image",
                                                   "cuda_peak_inference_mb"]].to_string(index=False), "",
                   f"{label}: " + ", ".join(f"{k}={v:.4f}" for k, v in means.items()), ""]
        if bench == "mvtec_ad2":
            md += ["Note: AD 2 uses a candidate cap (max_candidate_patches) before coreset selection: "
                   "a documented deviation from the original PatchCore procedure, equal across A/B/C.", ""]
    (out / "consistency.json").write_text(json.dumps(consistency, indent=2))
    (out / "aggregate.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    bad = [e for e, c in consistency.items() if not (c["consistent_config"] and c["consistent_device"])]
    if bad:
        print(f"WARNING: inconsistent config/device inside experiments: {bad}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
