"""Run the PatchCore baseline (fit memory bank + evaluate) for an experiment config.

Categories run SEQUENTIALLY, one at a time.

Examples (from the project root, inside the .venv):
    python scripts/run_patchcore.py --experiment configs/experiments/ad1_patchcore_256.yaml --categories bottle
    python scripts/run_patchcore.py --experiment configs/experiments/ad2_patchcore_tile512.yaml --categories can
    python scripts/run_patchcore.py --experiment ... --categories all            # full benchmark
    python scripts/run_patchcore.py --experiment ... --reuse-checkpoint          # evaluate saved memory bank
    python scripts/run_patchcore.py --experiment ... --fit-only                  # build memory bank only

Outputs: results/patchcore/<experiment>/<benchmark>/<category>/
         {metrics.json, metadata.json, per_image.csv, config_resolved.yaml, figures/, ...}
         results/patchcore/<experiment>/summary.csv  (rebuilt from all finished categories)
Memory banks: checkpoints/patchcore/<experiment>/<benchmark>/<category>.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.data.dataset_registry import DEFAULT_CONFIG, DatasetRegistry  # noqa: E402
from src.experiments.patchcore_runner import (  # noqa: E402
    PatchCoreExperiment,
    load_experiment_config,
    summary_row,
)
from src.utils.logger import setup_logging  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--categories", nargs="+", default=None, help='names or "all" (default: from config)')
    p.add_argument("--root", type=Path, default=None, help="dataset root override")
    p.add_argument("--device", default=None, help="auto | cpu | cuda (overrides config)")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--reuse-checkpoint", action="store_true", help="skip fitting if a matching memory bank exists")
    p.add_argument("--fit-only", action="store_true")
    p.add_argument("--max-images", type=int, default=None,
                   help="DEBUG/SMOKE ONLY: cap images per split (results are not valid baselines)")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def rebuild_summary(exp_dir: Path) -> pd.DataFrame | None:
    rows = []
    for meta_p in sorted(exp_dir.glob("*/*/metadata.json")):
        met_p = meta_p.with_name("metrics.json")
        if met_p.is_file():
            rows.append(summary_row(json.loads(meta_p.read_text()), json.loads(met_p.read_text())))
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(exp_dir / "summary.csv", index=False)
    return df


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_experiment_config(args.experiment)
    if args.device:
        cfg.setdefault("runtime", {})["device"] = args.device
    if args.batch_size:
        cfg.setdefault("runtime", {})["batch_size"] = args.batch_size
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.max_images:
        cfg.setdefault("debug", {})["max_images_per_split"] = args.max_images
        cfg["experiment"]["name"] += f"_DEBUG{args.max_images}"

    registry = DatasetRegistry.from_config(DEFAULT_CONFIG, root=args.root)
    bench = cfg["benchmark"]
    cats = args.categories or cfg.get("categories", "all")
    if cats in ("all", ["all"]):
        cats = registry.categories(bench)
    exp = PatchCoreExperiment(cfg, registry, output_root=args.output_root, progress=not args.no_progress,
                              reuse_checkpoint=args.reuse_checkpoint, fit_only=args.fit_only)
    exp.output_root.mkdir(parents=True, exist_ok=True)
    setup_logging(args.log_level, exp.output_root / "run.log")
    log = logging.getLogger("run_patchcore")
    log.info("experiment=%s benchmark=%s categories=%s device=%s", exp.name, bench, cats, exp.device)

    failed = []
    for cat in cats:                      # sequential by design
        try:
            exp.run_category(cat)
        except Exception:                 # keep going; report at the end
            log.error("category %s failed:\n%s", cat, traceback.format_exc())
            failed.append(cat)
    if not args.fit_only:
        df = rebuild_summary(exp.output_root)
        if df is not None:
            log.info("summary (%s):\n%s", exp.output_root / "summary.csv", df.to_string(index=False))
    if failed:
        log.error("failed categories: %s", failed)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
