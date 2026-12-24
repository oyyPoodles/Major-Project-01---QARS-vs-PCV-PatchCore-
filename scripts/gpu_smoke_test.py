"""GPU smoke test for the PatchCore pipeline on REAL dataset images (not a benchmark run).

Checks, in order (each recorded as PASS/FAIL):
  1. CUDA available          2. GPU model + memory          3. PatchCore initialises on the GPU
  4. pretrained WRN-50-2 tv_in1k weights loaded             5. feature extraction on sample images
  6. small memory bank built 7. anomaly inference (AD 1 resize-256 and AD 2 tiled 512)
  8. anomaly maps have the original image size              9. all outputs finite
 10. GPU memory + timings reported
 plus a CPU-vs-GPU numerical consistency check on one image with the same memory bank.

Results go to <results>/smoke/gpu_smoke/<timestamp>.json, never to benchmark folders.

    python scripts/gpu_smoke_test.py                       # Colab: must run on CUDA
    python scripts/gpu_smoke_test.py --allow-cpu           # local code-path check only (marked as such)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data.dataset_registry import DEFAULT_CONFIG, DatasetRegistry  # noqa: E402
from src.data.preprocessing import image_size, load_image  # noqa: E402
from src.experiments.patchcore_runner import _evenly_spaced, _train_batches, predict_image  # noqa: E402
from src.models.input_pipeline import ResizeView, TileView  # noqa: E402
from src.models.patchcore import PatchCore, PatchCoreConfig  # noqa: E402
from src.utils.cuda_check import configure_precision, nvidia_smi  # noqa: E402
from src.utils.environment import collect_environment  # noqa: E402
from src.utils.profiling import cuda_memory_snapshot, cuda_reset_peak, timed  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []
        self.info: dict = {}

    def check(self, name: str, ok: bool, detail="") -> bool:
        self.checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        return bool(ok)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(c["ok"] for c in self.checks)


def run_case(rep: Report, name: str, model: PatchCore, view, train, test, batch: int) -> None:
    shapes = [s for r in train for s in view.unit_shapes(*image_size(r.image_path)[::-1])]
    cuda_reset_peak()
    with timed() as t:
        fit = model.fit(lambda: _train_batches(train, view, batch), shapes, seed=0)
    rep.check(f"{name}: memory bank built", fit.memory_bank_size > 0,
              f"{fit.n_units} units, {fit.n_patches_total} patches -> {fit.n_candidates} candidates -> "
              f"{fit.memory_bank_size} (coreset on {fit.extra.get('coreset_device')})")
    rep.check(f"{name}: feature extraction", fit.feature_dim == 1536 or not model.config.pre_trained,
              f"dim={fit.feature_dim} grid={fit.feature_grid_hw}")
    case = {"fit_s": t["seconds"], "feature_extraction_s": fit.feature_extraction_s,
            "coreset_s": fit.coreset_s, "memory_bank_size": fit.memory_bank_size,
            "coreset_device": fit.extra.get("coreset_device"), "cuda_after_fit": cuda_memory_snapshot(),
            "images": []}
    for rec in test:
        img = load_image(rec.image_path, "RGB")
        with timed() as ti:
            pred = predict_image(model, view, img, batch)
        h, w = img.shape[:2]
        shapes_ok = all(m.shape == (h, w) for m in pred.maps.values())
        finite = np.isfinite(pred.score) and all(np.isfinite(m).all() for m in pred.maps.values())
        rep.check(f"{name}: {rec.split}/{'anomalous' if rec.label else 'normal'}/{rec.filename} map size == original {h}x{w}", shapes_ok,
                  str({k: m.shape for k, m in pred.maps.items()}))
        rep.check(f"{name}: {rec.split}/{'anomalous' if rec.label else 'normal'}/{rec.filename} outputs finite", finite, f"score={pred.score:.4f}")
        case["images"].append({"file": rec.filename, "label": rec.label, "condition": rec.condition,
                               "score": pred.score, "units": len(pred.unit_scores),
                               "inference_s": ti["seconds"]})
    case["cuda_after_inference"] = cuda_memory_snapshot()
    rep.info[name] = case


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--ad1-category", default="bottle")
    p.add_argument("--ad2-category", default="sheet_metal")
    p.add_argument("--backbone", default="wide_resnet50_2.tv_in1k")
    p.add_argument("--no-pretrained", action="store_true", help="tests only")
    p.add_argument("--allow-cpu", action="store_true", help="run the code path without CUDA (not a GPU test)")
    p.add_argument("--tile-size", type=int, default=512)
    p.add_argument("--results-root", type=Path,
                   default=Path(os.environ.get("QARS_RESULTS_ROOT", PROJECT_ROOT / "results")))
    args = p.parse_args(argv)

    rep = Report()
    cuda = torch.cuda.is_available()
    rep.check("1. CUDA available", cuda or args.allow_cpu,
              f"cuda={cuda}" + ("" if cuda else " (--allow-cpu: CPU dry run, NOT a GPU validation)"))
    if not cuda and not args.allow_cpu:
        return _finish(rep, args, "cpu")
    device = "cuda" if cuda else "cpu"
    rep.info["precision"] = configure_precision(False)
    if cuda:
        props = torch.cuda.get_device_properties(0)
        rep.check("2. GPU reported", True, f"{props.name}, {props.total_memory / 2**30:.1f} GiB, "
                                           f"CC {props.major}.{props.minor}, nvidia-smi: {nvidia_smi()}")
        rep.info["gpu"] = {"name": props.name, "total_mb": props.total_memory / 2 ** 20}
    rep.info["cuda_start"] = cuda_memory_snapshot()

    try:
        set_seed(0)
        cfg = PatchCoreConfig(backbone=args.backbone, pre_trained=not args.no_pretrained,
                              coreset_sampling_ratio=0.1, max_candidate_patches=20000)
        with timed() as t:
            model = PatchCore(cfg, device)
        rep.check("3. PatchCore initialised", next(model.model.parameters()).device.type == device,
                  f"device={device} init_s={t['seconds']:.1f}")
        tag = getattr(model.model.feature_extractor.feature_extractor, "pretrained_cfg", {}).get("tag")
        if not args.no_pretrained:
            rep.check("4. pretrained tv_in1k weights", tag == "tv_in1k" and cfg.pre_trained, f"tag={tag}")

        reg = DatasetRegistry.from_config(DEFAULT_CONFIG, root=args.root)
        rep.info["dataset_root"] = str(reg.root)

        ad1 = reg.load("mvtec_ad1", args.ad1_category)
        test1 = ad1.by_split("test")
        test1 = [next(r for r in test1 if r.label == 0), next(r for r in test1 if r.label == 1)]
        run_case(rep, "5-9. AD1 resize256", model, ResizeView((256, 256)),
                 _evenly_spaced(ad1.by_split("train"), 8), test1, 8)

        ad2 = reg.load("mvtec_ad2", args.ad2_category)
        pub = ad2.by_split("test_public")
        test2 = [next(r for r in pub if r.label == 0), next(r for r in pub if r.label == 1)]
        view2 = TileView(args.tile_size, 0.25, stitch_modes=("max", "center", "mean"))
        run_case(rep, "5-9. AD2 tiled", model, view2, _evenly_spaced(ad2.by_split("train"), 2), test2, 8)

        if cuda:   # same memory bank + same input, CPU vs GPU (one 256 px unit to keep it fast)
            cpu_model = PatchCore(cfg, "cpu")
            cpu_model.set_memory_bank(model.model.memory_bank.cpu())
            img = load_image(test2[-1].image_path, "RGB")
            view_c = ResizeView((256, 256))
            pred_gpu = predict_image(model, view_c, img, 8)
            with timed() as tc:
                pred_cpu = predict_image(cpu_model, view_c, img, 8)
            rel_s = abs(pred_cpu.score - pred_gpu.score) / max(1e-8, abs(pred_cpu.score))
            m_c, m_g = pred_cpu.maps["resize"], pred_gpu.maps["resize"]
            rel_m = float(np.abs(m_c - m_g).max() / max(1e-8, float(m_c.max() - m_c.min())))
            rep.check("CPU vs GPU consistency (rel < 1e-3)", rel_s < 1e-3 and rel_m < 1e-3,
                      f"score rel={rel_s:.2e}, map rel={rel_m:.2e}, cpu_s={tc['seconds']:.1f}")
        rep.info["cuda_end"] = cuda_memory_snapshot()
        rep.check("10. memory/timing recorded", True,
                  f"max_allocated_mb={(rep.info['cuda_end'] or {}).get('max_allocated_mb')}")
    except Exception as e:  # noqa: BLE001
        rep.check("smoke test raised no exception", False, repr(e))
        rep.info["traceback"] = traceback.format_exc()
        print(rep.info["traceback"])
    return _finish(rep, args, device)


def _finish(rep: Report, args, device: str) -> int:
    out = args.results_root / "smoke" / "gpu_smoke"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"gpu_smoke_{device}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"ok": rep.ok, "device": device, "cpu_dry_run": device == "cpu",
                                "note": "smoke test on a few images; NOT benchmark results",
                                "checks": rep.checks, "info": rep.info,
                                "environment": collect_environment(PROJECT_ROOT)}, indent=2, default=str))
    print(f"{'SMOKE TEST PASSED' if rep.ok else 'SMOKE TEST FAILED'} ({device}); record: {path}")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
