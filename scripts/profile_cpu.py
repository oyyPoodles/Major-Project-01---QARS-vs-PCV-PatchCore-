"""CPU profiling of the PatchCore pipeline for one (benchmark, category) and input config.

Not a benchmark run: no metrics are computed, and nothing is written to results/patchcore.
Reports (JSON + Markdown under results/profiling/<experiment>__<category>__<timestamp>/):

* CPU utilisation, RAM utilisation and peak RAM (psutil sampler, per phase)
* training: feature extraction s/unit per thread count; coreset projection and
  per-iteration time for both back-ends (anomalib, chunked_exact) per thread count,
  projected full coreset time, and a check that both back-ends select identical indices
* memory-bank size (exact: computed from the real candidate count and the ratio)
* inference: full prediction s/image, of which nearest-neighbour search s/image, per thread count

The kNN timing uses a memory bank of the TRUE size drawn at random from the real
candidates (search time depends on the bank size, not on which patches are in it).

    python scripts/profile_cpu.py --experiment configs/experiments/ad1_patchcore_256.yaml --category bottle
    python scripts/profile_cpu.py --experiment configs/experiments/ad2_patchcore_resize512.yaml --category sheet_metal \
        --threads 8 10 --coreset-iters 100
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""            # CPU profiling: never initialise CUDA
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data.dataset_registry import DEFAULT_CONFIG, DatasetRegistry  # noqa: E402
from src.data.preprocessing import image_size, load_image  # noqa: E402
from src.experiments.patchcore_runner import (  # noqa: E402
    PROTOCOLS,
    _evenly_spaced,
    _train_batches,
    load_experiment_config,
    predict_image,
)
from src.models.coreset import ChunkedKCenterGreedy, _kcenter_cls  # noqa: E402
from src.models.input_pipeline import build_view  # noqa: E402
from src.models.patchcore import PatchCore, PatchCoreConfig  # noqa: E402
from src.utils.environment import collect_environment  # noqa: E402
from src.utils.resource_monitor import ResourceMonitor  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def coreset_iterations(cls, candidates, ratio, iters, seed, **kw):
    """Projection + first ``iters`` greedy steps (same loop as Anomalib's select_coreset_idxs)."""
    set_seed(seed)
    s = cls(embedding=candidates, sampling_ratio=ratio, **kw)
    t0 = time.perf_counter()
    s.model.fit(s.embedding)
    s.features = s.model.transform(s.embedding)
    s.reset_distances()
    t_proj = time.perf_counter() - t0
    idx = torch.randint(high=s.n_observations, size=(1,)).squeeze()
    sel = [int(idx)]
    t0 = time.perf_counter()
    for _ in range(iters):
        s.update_distances(cluster_center=idx)
        s.min_distances.scatter_(0, idx.unsqueeze(0).unsqueeze(1), -torch.inf)
        idx = s.get_new_idx()
        sel.append(int(idx))
    per_iter = (time.perf_counter() - t0) / iters
    return {"projection_s": t_proj, "per_iteration_ms": per_iter * 1e3, "coreset_size": s.coreset_size,
            "projected_dims": int(s.features.shape[1]),
            "projected_full_coreset_s": t_proj + per_iter * (s.coreset_size - 1)}, sel


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--category", required=True)
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--threads", type=int, nargs="+", default=[4, 6, 8, 10, 12])
    p.add_argument("--embed-units", type=int, default=24, help="train units timed per thread count")
    p.add_argument("--test-images", type=int, default=12, help="test images timed per thread count")
    p.add_argument("--coreset-iters", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "profiling")
    args = p.parse_args(argv)

    cfg = load_experiment_config(args.experiment)
    bench, name = cfg["benchmark"], cfg["experiment"]["name"]
    proto = PROTOCOLS[bench]
    seed = int(cfg.get("seed", 42))
    reg = DatasetRegistry.from_config(DEFAULT_CONFIG, root=args.root)
    index = reg.load(bench, args.category)
    train = index.by_split(proto["train_split"])
    test = _evenly_spaced(index.by_split(proto["test_split"]), args.test_images)
    view = build_view(cfg["input"])
    mcfg = PatchCoreConfig.from_dict(cfg["model"])
    out = args.output / f"{name}__{args.category}__{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    rep = {"experiment": name, "benchmark": bench, "category": args.category, "input": view.describe(),
           "model": cfg["model"], "seed": seed, "threads_tested": args.threads,
           "note": "profiling only; no metrics; not a benchmark result"}
    mon = ResourceMonitor(0.25).start()
    print(f"profiling {name} {bench}/{args.category}: {len(train)} train images, threads {args.threads}")

    mon.begin("model_load")
    set_seed(seed)
    model = PatchCore(mcfg, "cpu")
    shapes = [s for r in train for s in view.unit_shapes(*image_size(r.image_path)[::-1])]

    # ---- 1. feature extraction vs threads (first N units)
    mon.begin("embed_scaling")
    sub = _evenly_spaced(train, max(1, args.embed_units // max(1, len(shapes) // len(train))))
    batches = list(_train_batches(sub, view, args.batch_size))
    n_units = sum(b.shape[0] for b in batches)
    rep["embed"] = {}
    for th in args.threads:
        torch.set_num_threads(th)
        model.embed(batches[0][:1])                        # warm-up
        t0 = time.perf_counter()
        for b in batches:
            model.embed(b)
        rep["embed"][th] = {"s_per_unit": (time.perf_counter() - t0) / n_units, "units": n_units}
        print(f"  embed   threads={th:2d}: {rep['embed'][th]['s_per_unit']:.3f} s/unit")
    best_embed = min(rep["embed"], key=lambda t: rep["embed"][t]["s_per_unit"])

    # ---- 2. real candidates (all training units, same code path as fit)
    mon.begin("candidate_extraction")
    torch.set_num_threads(best_embed)
    t0 = time.perf_counter()
    set_seed(seed)
    candidates, fit = model.extract_candidates(lambda: _train_batches(train, view, args.batch_size), shapes, seed)
    rep["candidates"] = {"n_units": fit.n_units, "n_patches_total": fit.n_patches_total,
                         "n_candidates": fit.n_candidates, "feature_dim": fit.feature_dim,
                         "candidates_mb": candidates.numel() * 4 / 2 ** 20,
                         "extraction_s": time.perf_counter() - t0, "threads": best_embed}
    ratio = mcfg.coreset_sampling_ratio
    bank_size = int(fit.n_candidates * ratio)
    rep["memory_bank"] = {"entries": bank_size, "mb": bank_size * fit.feature_dim * 4 / 2 ** 20,
                          "coreset_sampling_ratio": ratio,
                          "max_candidate_patches": mcfg.max_candidate_patches}
    print(f"  candidates: {fit.n_candidates} x {fit.feature_dim} ({rep['candidates']['candidates_mb']:.0f} MB) "
          f"in {rep['candidates']['extraction_s']:.0f}s -> memory bank {bank_size}")

    # ---- 3. coreset back-ends vs threads
    mon.begin("coreset_scaling")
    rep["coreset"] = {"anomalib": {}, "chunked_exact": {}}
    for th in args.threads:
        torch.set_num_threads(th)
        r_a, sel_a = coreset_iterations(_kcenter_cls(), candidates, ratio, args.coreset_iters, seed)
        r_c, sel_c = coreset_iterations(ChunkedKCenterGreedy, candidates, ratio, args.coreset_iters, seed)
        r_c["identical_selection_to_anomalib"] = sel_a == sel_c
        rep["coreset"]["anomalib"][th], rep["coreset"]["chunked_exact"][th] = r_a, r_c
        print(f"  coreset threads={th:2d}: anomalib {r_a['per_iteration_ms']:.1f} ms/it "
              f"(full ~{r_a['projected_full_coreset_s']:.0f}s) | chunked_exact {r_c['per_iteration_ms']:.1f} ms/it "
              f"(full ~{r_c['projected_full_coreset_s']:.0f}s) identical={sel_a == sel_c}")

    # ---- 4. inference + kNN vs threads (bank of the true size)
    mon.begin("inference_scaling")
    g = torch.Generator().manual_seed(seed)
    model.set_memory_bank(candidates[torch.randperm(candidates.shape[0], generator=g)[:bank_size]].clone())
    del candidates
    imgs = [load_image(r.image_path, "RGB") for r in test]
    rep["inference"] = {}
    for th in args.threads:
        torch.set_num_threads(th)
        predict_image(model, view, imgs[0], args.batch_size)      # warm-up
        model.reset_timers()
        t0 = time.perf_counter()
        n_u = 0
        for img in imgs:
            n_u += len(predict_image(model, view, img, args.batch_size).unit_scores)
        tot = time.perf_counter() - t0
        rep["inference"][th] = {"s_per_image": tot / len(imgs), "knn_s_per_image": model.timers["knn_s"] / len(imgs),
                                "units_per_image": n_u / len(imgs), "images": len(imgs)}
        print(f"  infer   threads={th:2d}: {tot / len(imgs):.3f} s/img (kNN {model.timers['knn_s'] / len(imgs):.3f})")
    mon.end()
    mon.stop()

    best_c = min(args.threads, key=lambda t: rep["coreset"]["chunked_exact"][t]["per_iteration_ms"])
    best_i = min(args.threads, key=lambda t: rep["inference"][t]["s_per_image"])
    rep["best_threads"] = {"embed": best_embed, "coreset_chunked_exact": best_c, "inference": best_i}
    rep["projection"] = {
        "threads": best_c,
        "fit_s": rep["embed"][best_embed]["s_per_unit"] * fit.n_units
        + rep["coreset"]["chunked_exact"][best_c]["projected_full_coreset_s"],
        "test_inference_s": rep["inference"][best_i]["s_per_image"] * len(index.by_split(proto["test_split"]))
        + (rep["inference"][best_i]["s_per_image"] * len(index.by_split(proto["val_split"])) if proto["val_split"] else 0),
    }
    rep["resources"] = mon.summary()
    rep["environment"] = collect_environment(PROJECT_ROOT)
    (out / "profile.json").write_text(json.dumps(rep, indent=2, default=str))
    (out / "profile.md").write_text(render_md(rep), encoding="utf-8")
    print(render_md(rep))
    print(f"written: {out}")
    return 0


def render_md(r: dict) -> str:
    th = r["threads_tested"]
    L = [f"# CPU profile: {r['experiment']} / {r['benchmark']}/{r['category']}", "",
         f"Input: `{r['input']}`. {r['note']}.", "",
         f"Candidates: {r['candidates']['n_candidates']:,} x {r['candidates']['feature_dim']} "
         f"({r['candidates']['candidates_mb']:.0f} MB), extracted in {r['candidates']['extraction_s']:.0f} s "
         f"({r['candidates']['threads']} threads). Memory bank: **{r['memory_bank']['entries']:,}** entries "
         f"({r['memory_bank']['mb']:.0f} MB), ratio {r['memory_bank']['coreset_sampling_ratio']}.", "",
         "| threads | embed s/unit | coreset anomalib ms/it | coreset chunked_exact ms/it | identical | "
         "full coreset chunked (s) | inference s/img | kNN s/img |",
         "|---|---|---|---|---|---|---|---|"]
    for t in th:
        a, c = r["coreset"]["anomalib"][t], r["coreset"]["chunked_exact"][t]
        L.append(f"| {t} | {r['embed'][t]['s_per_unit']:.3f} | {a['per_iteration_ms']:.1f} | "
                 f"{c['per_iteration_ms']:.1f} | {c['identical_selection_to_anomalib']} | "
                 f"{c['projected_full_coreset_s']:.0f} | {r['inference'][t]['s_per_image']:.3f} | "
                 f"{r['inference'][t]['knn_s_per_image']:.3f} |")
    res = r["resources"]
    L += ["", f"Best threads: {r['best_threads']}. Projected fit {r['projection']['fit_s']:.0f} s, "
              f"inference (val+test) {r['projection']['test_inference_s']:.0f} s.", "",
          f"RAM: process peak {res['process_peak_rss_os_mb']:.0f} MB (OS peak working set), "
          f"system total {res['system_ram_total_mb']:.0f} MB, min available "
          f"{res['overall'].get('system_ram_available_min_mb', float('nan')):.0f} MB. "
          f"Logical CPUs {res['logical_cpus']}, physical {res['physical_cpus']}.", "",
          "| phase | wall s | RSS peak MB | process CPU mean % | system CPU mean % | min available RAM MB |",
          "|---|---|---|---|---|---|"]
    for ph, v in res["phases"].items():
        if v.get("n_samples"):
            L.append(f"| {ph} | {v['wall_s']:.0f} | {v['rss_peak_mb']:.0f} | {v['process_cpu_mean_pct']:.0f} | "
                     f"{v['system_cpu_mean_pct']:.0f} | {v['system_ram_available_min_mb']:.0f} |")
    L.append("\nCPU % = share of all logical CPUs (100 % = all busy).")
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
