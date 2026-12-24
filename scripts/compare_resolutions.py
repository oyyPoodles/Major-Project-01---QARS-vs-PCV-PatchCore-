"""Aggregate MEASURED results of the MVTec AD 2 resolution comparison (A/B/C).

Reads results/patchcore/<experiment>/mvtec_ad2/<category>/{metrics,metadata}.json
for each experiment and writes side-by-side tables. Nothing is computed that
was not measured; missing runs are reported as missing.

    python scripts/compare_resolutions.py
    python scripts/compare_resolutions.py --experiments ad2_patchcore_resize256 ad2_patchcore_tile512
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPS = ["ad2_patchcore_resize256", "ad2_patchcore_resize512", "ad2_patchcore_tile512"]


def load(exp_root: Path, exp: str, bench: str) -> list[tuple[str, dict, dict]]:
    out = []
    for meta_p in sorted((exp_root / exp / bench).glob("*/metadata.json")):
        met_p = meta_p.with_name("metrics.json")
        if met_p.is_file() and (meta_p.parent / "COMPLETE.json").is_file():   # completed runs only
            out.append((meta_p.parent.name, json.loads(meta_p.read_text()), json.loads(met_p.read_text())))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiments", nargs="+", default=DEFAULT_EXPS)
    p.add_argument("--benchmark", default="mvtec_ad2")
    p.add_argument("--results-root", type=Path,
                   default=Path(os.environ.get("QARS_RESULTS_ROOT", PROJECT_ROOT / "results")) / "patchcore")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args(argv)
    out_dir = args.output or args.results_root / "resolution_comparison"

    main_rows, group_rows, missing = [], [], []
    for exp in args.experiments:
        runs = load(args.results_root, exp, args.benchmark)
        if not runs:
            missing.append(exp)
        for cat, meta, met in runs:
            lim = met["aupro_fpr_limits"][0]
            key = f"aupro@{lim:g}"
            for mode, groups in met["pixel"].items():
                px = groups["all"]
                by_size = px.get(f"aupro_by_region_size@{lim:g}", {})
                main_rows.append({
                    "experiment": exp, "category": cat, "map_mode": mode,
                    "primary_map_mode": mode == met["primary_map_mode"],
                    "input": json.dumps(meta["input"]),
                    "image_auroc": met["image"]["all"]["image_auroc"],
                    "pixel_auroc": px["pixel_auroc"], key: px[key],
                    **{f"{key}_{n}_regions": v["aupro"] for n, v in by_size.items()},
                    **{f"n_{n}_regions": v["n_regions"] for n, v in by_size.items()},
                    "memory_bank_size": meta["fit"]["memory_bank_size"],
                    "n_train_patches": meta["fit"]["n_patches_total"],
                    "n_candidates": meta["fit"]["n_candidates"],
                    "fit_s": meta["timing_s"]["fit_total"],
                    "infer_s_per_image": meta["timing_s"]["test_inference_per_image_mean"],
                    "peak_rss_mb": meta["memory_mb"]["process_peak_rss_end"],
                    "cuda_peak_inference_mb": meta["memory_mb"]["cuda_peak_inference"],
                    "device": meta["device"], "config_hash": meta.get("config_hash"),
                    "max_candidate_patches": meta["model"].get("max_candidate_patches"),
                })
                for g, v in groups.items():
                    if g.startswith("_") or g == "all":
                        continue
                    group_rows.append({"experiment": exp, "category": cat, "map_mode": mode, "group": g,
                                       "image_auroc": met["image"].get(g, {}).get("image_auroc"),
                                       "pixel_auroc": v["pixel_auroc"], key: v[key],
                                       "n_images": v["n_images"], "n_regions": v["n_regions"]})
    out_dir.mkdir(parents=True, exist_ok=True)
    if main_rows:
        df = pd.DataFrame(main_rows)
        df.to_csv(out_dir / "comparison.csv", index=False)
        pd.DataFrame(group_rows).to_csv(out_dir / "comparison_by_condition.csv", index=False)
        md = ["# MVTec AD 2 resolution comparison (measured)", "",
              f"Missing experiments: {missing or 'none'}", "",
              df.to_markdown(index=False, floatfmt=".4f") if _has_tabulate() else df.to_string(index=False)]
        (out_dir / "comparison.md").write_text("\n".join(md), encoding="utf-8")
        print(df.to_string(index=False))
    print(f"missing experiments: {missing or 'none'}")
    print(f"written to {out_dir}")
    return 0


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401

        return True
    except ImportError:
        return False


if __name__ == "__main__":
    sys.exit(main())
