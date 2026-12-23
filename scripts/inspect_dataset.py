"""Inspect the MVTec AD 1 / AD 2 datasets and write reports.

Usage (from the project root):
    python scripts/inspect_dataset.py
    python scripts/inspect_dataset.py --select mvtec_ad2/can --quick
    python scripts/inspect_dataset.py --root /content/Dataset          # e.g. Colab

Outputs (default results/dataset_inspection/):
    summary.json, summary.md, category_summary.csv, records.csv, issues.csv,
    figures/*.png, inspection.log

The dataset is only read, never modified.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_inspection import inspect_indices, make_figures, write_reports  # noqa: E402
from src.data.dataset_registry import DEFAULT_CONFIG, DatasetRegistry  # noqa: E402
from src.utils.logger import setup_logging  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="dataset YAML config")
    p.add_argument("--root", type=Path, default=None,
                   help="dataset root override (else $QARS_DATASET_ROOT, else config)")
    p.add_argument("--select", nargs="*", default=None,
                   help='selection specs, e.g. "mvtec_ad1" "mvtec_ad2/can" (default: all)')
    p.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "dataset_inspection")
    p.add_argument("--quick", action="store_true",
                   help="read file headers only (no full decode; skips corruption and mask-content checks)")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    setup_logging(args.log_level, args.output / "inspection.log")
    log = logging.getLogger("inspect_dataset")

    registry = DatasetRegistry.from_config(args.config, root=args.root)
    log.info("Dataset root: %s", registry.root)
    manifest = registry.verify_manifest()
    if not manifest.root_exists:
        log.error("Dataset root does not exist: %s", registry.root)
        return 2
    for bench in registry.benchmarks:
        log.info("%s: manifest missing=%s unlisted=%s", bench,
                 manifest.missing.get(bench) or "none", manifest.unlisted.get(bench) or "none")
    if manifest.unclaimed_dirs:
        log.warning("Directories matching no benchmark layout: %s", manifest.unclaimed_dirs)
    if manifest.ambiguous_dirs:
        log.error("Directories matching several benchmark layouts: %s", manifest.ambiguous_dirs)

    t0 = time.perf_counter()
    pairs = registry.select(args.select)
    present = [(b, c) for b, c in pairs if c not in manifest.missing.get(b, [])]
    for b, c in sorted(set(pairs) - set(present)):
        log.error("Skipping %s/%s: category directory missing or not recognised.", b, c)
    indices = [registry.load(b, c) for b, c in present]
    log.info("Indexed %d categories, %d images in %.1fs", len(indices),
             sum(len(i.records) for i in indices), time.perf_counter() - t0)

    result = inspect_indices(indices, registry.root, decode=not args.quick, workers=args.workers,
                             manifest=manifest, progress=not args.no_progress)
    summary = write_reports(result, args.output)
    if not args.no_figures:
        figs = make_figures(result, args.output)
        log.info("Wrote %d figures to %s", len(figs), args.output / "figures")

    for bench, b in summary["benchmarks"].items():
        log.info("%s: %d images | normal %d | anomalous %d | unlabeled %d | masks present %d missing %d",
                 bench, b["n_images"], b["n_normal"], b["n_anomalous"], b["n_unlabeled"],
                 b["masks"]["present"], b["masks"]["missing"])
    log.info("Unreadable images: %d", len(summary["unreadable_files"]))
    log.info("Issue counts: %s", json.dumps(summary["issue_counts"]) if summary["issue_counts"] else "none")
    log.info("Reports written to %s (%.1fs total)", args.output, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
