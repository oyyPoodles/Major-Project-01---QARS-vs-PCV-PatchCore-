"""Run the PatchCore baseline (fit memory bank + evaluate) for an experiment config.

Categories run SEQUENTIALLY, one at a time. Safe to re-run after a crash or a
Colab disconnect:
* a category with a COMPLETE.json marker is skipped (results are never overwritten);
* a partial category folder is archived as <category>__incomplete_<timestamp>;
* with --reuse-checkpoint a saved memory bank (same config hash, same device type)
  is reused instead of refitting;
* an experiment folder whose completed categories used a different configuration
  is refused (use a new experiment name for a changed configuration).

Examples (from the project root):
    python scripts/run_patchcore.py --experiment configs/experiments/ad1_patchcore_256.yaml --categories bottle
    python scripts/run_patchcore.py --experiment configs/experiments/ad2_patchcore_tile512.yaml --categories can \
        --device cuda --reuse-checkpoint
    python scripts/run_patchcore.py --experiment ... --categories all

Roots (precedence: CLI > environment > default):
    results:      --results-root    | $QARS_RESULTS_ROOT    | <project>/results
    checkpoints:  --checkpoint-root | $QARS_CHECKPOINT_ROOT | <project>/checkpoints
Outputs:  <results>/patchcore/<experiment>/<benchmark>/<category>/...
          <results>/patchcore/<experiment>/{summary.csv, run_status.jsonl, failures.jsonl, run.log}
DEBUG runs (--max-images) go to <results>/smoke/patchcore/... and never mix with benchmark results.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("TQDM_MININTERVAL", "30")   # keep coreset progress bars from flooding logs
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# A runtime overlay may only change HOW a run executes, never what it computes.
OVERLAY_ALLOWED = {"runtime": None, "evaluation": {"map_cache", "figures"}}


def _arg(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def preconfigure_env(argv) -> None:
    """Runs BEFORE torch is imported. CPU runs hide CUDA entirely (no CUDA initialisation);
    thread counts from the overlay / --num-threads go to OpenMP/MKL as well as torch."""
    import yaml

    rt = {}
    if _arg(argv, "--runtime"):
        rt = (yaml.safe_load(Path(_arg(argv, "--runtime")).read_text()) or {}).get("runtime", {}) or {}
    device = _arg(argv, "--device") or rt.get("device")
    threads = _arg(argv, "--num-threads") or rt.get("num_threads")
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if threads:
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(threads))


if __name__ == "__main__":
    preconfigure_env(sys.argv[1:])
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.data.dataset_registry import DEFAULT_CONFIG, DatasetRegistry  # noqa: E402
from src.experiments.patchcore_runner import (  # noqa: E402
    COMPLETE_MARKER,
    PatchCoreExperiment,
    config_hash,
    deep_merge,
    is_complete,
    load_experiment_config,
    summary_row,
)
from src.utils.logger import setup_logging  # noqa: E402
from src.utils.profiling import cuda_memory_snapshot  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--categories", nargs="+", default=None, help='names or "all" (default: from config)')
    p.add_argument("--root", type=Path, default=None, help="dataset root override (else $QARS_DATASET_ROOT)")
    p.add_argument("--runtime", type=Path, default=None,
                   help="runtime overlay YAML, e.g. configs/runtime/cpu_local.yaml (execution settings only)")
    p.add_argument("--device", default=None, help="auto | cpu | cuda (overrides config)")
    p.add_argument("--num-threads", type=int, default=None, help="torch intra-op threads (overrides config)")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--results-root", type=Path, default=None)
    p.add_argument("--checkpoint-root", type=Path, default=None)
    p.add_argument("--reuse-checkpoint", action="store_true",
                   help="skip fitting if a memory bank with the same config hash and device type exists")
    p.add_argument("--fit-only", action="store_true")
    p.add_argument("--max-images", type=int, default=None,
                   help="DEBUG/SMOKE ONLY: evenly spaced subset per split; written under <results>/smoke/")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def _root(cli: Path | None, env: str, default: Path) -> Path:
    return Path(cli or os.environ.get(env) or default)


def load_runtime_overlay(path: Path) -> dict:
    """Read a runtime overlay and refuse any key that could change results."""
    import yaml

    ov = yaml.safe_load(Path(path).read_text()) or {}
    for top, val in ov.items():
        if top not in OVERLAY_ALLOWED:
            raise ValueError(f"runtime overlay {path}: key '{top}' not allowed (only {sorted(OVERLAY_ALLOWED)})")
        allowed = OVERLAY_ALLOWED[top]
        if allowed is not None and not set(val or {}) <= allowed:
            raise ValueError(f"runtime overlay {path}: {top}.{sorted(set(val) - allowed)} not allowed")
    return ov


def completed_hashes(exp_dir: Path) -> dict[str, str]:
    out = {}
    for marker in exp_dir.glob(f"*/*/{COMPLETE_MARKER}"):
        out[f"{marker.parent.parent.name}/{marker.parent.name}"] = json.loads(marker.read_text()).get("config_hash")
    return out


def rebuild_summary(exp_dir: Path) -> pd.DataFrame | None:
    """summary.csv from COMPLETED categories only."""
    rows = []
    for meta_p in sorted(exp_dir.glob("*/*/metadata.json")):
        if not is_complete(meta_p.parent):
            continue
        met_p = meta_p.with_name("metrics.json")
        rows.append(summary_row(json.loads(meta_p.read_text()), json.loads(met_p.read_text())))
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(exp_dir / "summary.csv", index=False)
    return df


def _event(path: Path, **kw) -> None:
    kw = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **kw}
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(kw, default=str) + "\n")


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_experiment_config(args.experiment)
    if args.runtime:
        cfg = deep_merge(cfg, load_runtime_overlay(args.runtime))
        cfg["runtime"]["overlay"] = args.runtime.as_posix()
    if args.num_threads:
        cfg.setdefault("runtime", {})["num_threads"] = args.num_threads
    if args.device:
        cfg.setdefault("runtime", {})["device"] = args.device
    if args.batch_size:
        cfg.setdefault("runtime", {})["batch_size"] = args.batch_size
    if args.seed is not None:
        cfg["seed"] = args.seed

    results_root = _root(args.results_root, "QARS_RESULTS_ROOT", PROJECT_ROOT / "results")
    ckpt_root = _root(args.checkpoint_root, "QARS_CHECKPOINT_ROOT", PROJECT_ROOT / "checkpoints")
    if args.max_images:
        cfg.setdefault("debug", {})["max_images_per_split"] = args.max_images
        cfg["experiment"]["name"] += f"_DEBUG{args.max_images}"
        results_root, ckpt_root = results_root / "smoke", ckpt_root / "smoke"

    registry = DatasetRegistry.from_config(DEFAULT_CONFIG, root=args.root)
    bench = cfg["benchmark"]
    cats = args.categories or cfg.get("categories", "all")
    if cats in ("all", ["all"]):
        cats = registry.categories(bench)
    exp = PatchCoreExperiment(cfg, registry, output_root=results_root / "patchcore",
                              checkpoint_root=ckpt_root / "patchcore", progress=not args.no_progress,
                              reuse_checkpoint=args.reuse_checkpoint, fit_only=args.fit_only)
    exp.output_root.mkdir(parents=True, exist_ok=True)
    setup_logging(args.log_level, exp.output_root / "run.log")
    log = logging.getLogger("run_patchcore")
    chash = config_hash(cfg)
    log.info("experiment=%s benchmark=%s categories=%s device=%s config_hash=%s dataset=%s results=%s",
             exp.name, bench, cats, exp.device, chash, registry.root, exp.output_root)

    mismatched = {k: h for k, h in completed_hashes(exp.output_root).items() if h != chash}
    if mismatched:
        log.error("experiment folder %s already holds completed categories with a different configuration: "
                  "%s (current %s). Use a new experiment name; nothing was run.", exp.output_root, mismatched, chash)
        return 2

    status, failures = exp.output_root / "run_status.jsonl", exp.output_root / "failures.jsonl"
    failed = []
    for cat in cats:                      # sequential by design
        _event(status, category=cat, event="start", config_hash=chash, device=exp.device,
               cuda=cuda_memory_snapshot())
        t0 = time.perf_counter()
        try:
            res = exp.run_category(cat)
            _event(status, category=cat, event="skipped_complete" if res.get("skipped") else "complete",
                   seconds=time.perf_counter() - t0, cuda=cuda_memory_snapshot(),
                   image_auroc=res.get("image_auroc"))
        except Exception as exc:          # keep going; report at the end
            tb = traceback.format_exc()
            log.error("category %s failed:\n%s", cat, tb)
            _event(status, category=cat, event="failed", seconds=time.perf_counter() - t0,
                   cuda=cuda_memory_snapshot(), error=repr(exc))
            _event(failures, category=cat, config_hash=chash, error=repr(exc), traceback=tb)
            failed.append(cat)
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
        if not args.fit_only:
            rebuild_summary(exp.output_root)     # intermediate aggregation after every category
    df = None if args.fit_only else rebuild_summary(exp.output_root)
    if df is not None:
        log.info("summary (%s):\n%s", exp.output_root / "summary.csv", df.to_string(index=False))
    if failed:
        log.error("failed categories: %s (details: %s)", failed, failures)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
