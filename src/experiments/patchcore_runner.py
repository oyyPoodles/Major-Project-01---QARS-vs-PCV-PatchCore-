"""Run the PatchCore baseline on one (benchmark, category) and write all outputs.

Benchmark protocols (kept separate):

MVTec AD 1  train: train/good | validation: none | test: test (all labelled)
            AUPRO FPR limit 0.30 | image-level breakdown per defect type
MVTec AD 2  train: train/good (regular lighting only) | validation: validation/good
            test: test_public only (labelled) | AUPRO FPR limit 0.05
            metrics overall, per lighting condition, and seen (regular) vs unseen.
            test_private / test_private_mixed are never loaded.

All pixel metrics are computed at the ORIGINAL image resolution (maps from
resized inputs are upsampled bilinearly; tiled maps are stitched natively).

Thresholds for confusion matrices (always named explicitly in the outputs):
* ``val_mean_plus_3std``: mean + k*std of NORMAL VALIDATION scores (image level:
  image scores; pixel level: all validation pixels). Deployable. MVTec AD 2 only.
* ``oracle_f1_test``: F1-optimal threshold chosen ON THE TEST SET. Optimistic,
  not deployable; reported for reference only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import logging
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.base import CategoryIndex, SampleRecord
from src.data.dataset_registry import DEFAULT_CONFIG, PROJECT_ROOT, DatasetRegistry
from src.data.preprocessing import image_size, load_image, load_mask
from src.evaluation.metrics import (
    PixelConfusion,
    PixelCurveAccumulator,
    RunningStats,
    confusion_at_threshold,
    f1_optimal_threshold,
    image_auroc,
)
from src.evaluation.visualization import save_examples, save_score_histogram
from src.models.input_pipeline import MergedPrediction, TileView, build_view
from src.models.patchcore import FitReport, PatchCore, PatchCoreConfig
from src.utils.device import get_device
from src.utils.environment import collect_environment
from src.utils.profiling import (
    cuda_memory_snapshot,
    cuda_peak_mb,
    cuda_reset_peak,
    process_peak_rss_mb,
    timed,
)
from src.utils.resource_monitor import ResourceMonitor
from src.utils.seed import set_seed

log = logging.getLogger(__name__)

PROTOCOLS = {
    "mvtec_ad1": {"train_split": "train", "val_split": None, "test_split": "test",
                  "image_group_field": "defect_type", "pixel_group_field": None,
                  "aupro_fpr_limits": [0.30], "train_condition": None},
    "mvtec_ad2": {"train_split": "train", "val_split": "validation", "test_split": "test_public",
                  "image_group_field": "condition", "pixel_group_field": "condition",
                  "aupro_fpr_limits": [0.05], "train_condition": "regular"},
}
SEEN_CONDITION = "regular"
PATCHCORE_DEFAULTS = PROJECT_ROOT / "configs" / "patchcore.yaml"


# ================================================================ config
def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_experiment_config(path: Path | str) -> dict:
    """Experiment YAML merged on top of configs/patchcore.yaml defaults."""
    with open(PATCHCORE_DEFAULTS, encoding="utf-8") as fh:
        base = yaml.safe_load(fh)
    with open(path, encoding="utf-8") as fh:
        exp = yaml.safe_load(fh)
    cfg = deep_merge(base, exp)
    cfg.setdefault("experiment", {})["config_path"] = str(Path(path))
    return cfg


COMPLETE_MARKER = "COMPLETE.json"
_HASH_EXCLUDE_EVAL = ("figures", "map_cache")   # do not affect any reported number


def config_hash(cfg: dict) -> str:
    """Hash of every setting that can change results (not runtime/device/paths).
    Used to refuse mixing configurations inside one experiment folder."""
    relevant = {
        "benchmark": cfg.get("benchmark"),
        "seed": cfg.get("seed"),
        "model": cfg.get("model"),
        "input": cfg.get("input"),
        "evaluation": {k: v for k, v in (cfg.get("evaluation") or {}).items() if k not in _HASH_EXCLUDE_EVAL},
        "debug": cfg.get("debug"),
        "allow_tf32": bool((cfg.get("runtime") or {}).get("allow_tf32", False)),
        # bitwise-identical back-ends are still kept apart (original vs optimised configurations)
        "coreset_impl": (cfg.get("runtime") or {}).get("coreset_impl", "anomalib"),
    }
    blob = json.dumps(relevant, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def is_complete(category_dir: Path) -> bool:
    return (category_dir / COMPLETE_MARKER).is_file()


# ================================================================ map storage
class MapStore:
    """Holds full-resolution anomaly maps in memory or as .npy files on disk."""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = cache_dir
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
        self._items: list = []
        self.min, self.max = np.inf, -np.inf

    def append(self, amap: np.ndarray) -> None:
        amap = np.ascontiguousarray(amap, dtype=np.float32)
        self.min = min(self.min, float(amap.min()))
        self.max = max(self.max, float(amap.max()))
        if self.cache_dir is None:
            self._items.append(amap)
        else:
            p = self.cache_dir / f"{len(self._items):05d}.npy"
            np.save(p, amap)
            self._items.append(p)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, i: int) -> np.ndarray:
        item = self._items[i]
        return item if isinstance(item, np.ndarray) else np.load(item)

    def cleanup(self) -> None:
        if self.cache_dir is not None and self.cache_dir.exists():
            shutil.rmtree(self.cache_dir, ignore_errors=True)


# ================================================================ data streaming
def _evenly_spaced(records: list, n: int) -> list:
    """Deterministic subset of size n spread over the (sorted) list, so a debug
    subset of test_public still contains normal and anomalous images of several conditions."""
    if n >= len(records):
        return list(records)
    idx = np.linspace(0, len(records) - 1, n).round().astype(int)
    return [records[i] for i in sorted(set(idx.tolist()))]


def _prefetch(records: list[SampleRecord]) -> Iterator[tuple[SampleRecord, np.ndarray, float]]:
    """Yield (record, RGB image, load seconds) while decoding the next image in a thread."""
    def load(r):
        t0 = time.perf_counter()
        img = load_image(r.image_path, "RGB")
        return img, time.perf_counter() - t0

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(load, records[0]) if records else None
        for i, rec in enumerate(records):
            img, dt = fut.result()
            fut = pool.submit(load, records[i + 1]) if i + 1 < len(records) else None
            yield rec, img, dt


def _train_batches(records: list[SampleRecord], view, batch_size: int) -> Iterator[torch.Tensor]:
    buf: list[torch.Tensor] = []
    for _, img, _ in _prefetch(records):
        for unit in view.make_units(img):
            if buf and unit.tensor.shape != buf[0].shape:
                yield torch.stack(buf)
                buf = []
            buf.append(unit.tensor)
            if len(buf) == batch_size:
                yield torch.stack(buf)
                buf = []
    if buf:
        yield torch.stack(buf)


def predict_image(model: PatchCore, view, img: np.ndarray, batch_size: int) -> MergedPrediction:
    h, w = img.shape[:2]
    units = view.make_units(img)
    scores, maps = [], []
    for i in range(0, len(units), batch_size):
        chunk = units[i:i + batch_size]
        if len({u.tensor.shape for u in chunk}) > 1:      # mixed tile shapes: one by one
            for u in chunk:
                s, m = model.predict(u.tensor[None])
                scores.extend(s), maps.extend(m)
        else:
            s, m = model.predict(torch.stack([u.tensor for u in chunk]))
            scores.extend(s), maps.extend(m)
    if isinstance(view, TileView):
        return view.merge(maps, scores, h, w, tiles=[u.meta for u in units])
    return view.merge(maps, scores, h, w)


# ================================================================ runner
class PatchCoreExperiment:
    def __init__(self, cfg: dict, registry: Optional[DatasetRegistry] = None,
                 output_root: Optional[Path] = None, checkpoint_root: Optional[Path] = None,
                 progress: bool = True, reuse_checkpoint: bool = False, fit_only: bool = False) -> None:
        self.cfg = cfg
        self.reuse_checkpoint = reuse_checkpoint
        self.fit_only = fit_only
        self.registry = registry or DatasetRegistry.from_config(DEFAULT_CONFIG)
        exp = cfg["experiment"]
        self.name = exp["name"]
        self.output_root = Path(output_root or PROJECT_ROOT / "results" / "patchcore") / self.name
        self.checkpoint_root = Path(checkpoint_root or PROJECT_ROOT / "checkpoints" / "patchcore") / self.name
        self.progress = progress
        rt = cfg.get("runtime", {})
        self.device = get_device(rt.get("device", "auto"))
        if rt.get("num_threads"):
            torch.set_num_threads(int(rt["num_threads"]))
        self.batch_size = int(rt.get("batch_size", 8))
        self.coreset_impl = str(rt.get("coreset_impl", "anomalib"))
        self.runtime_overlay = rt.get("overlay")
        from src.utils.cuda_check import configure_precision

        self.precision = configure_precision(bool(rt.get("allow_tf32", False)))
        self.seed = int(cfg.get("seed", exp.get("seed", 42)))

    # --------------------------------------------------------------- helpers
    def _bar(self, total: int, desc: str):
        if not self.progress:
            return None
        from tqdm import tqdm

        return tqdm(total=total, desc=desc, unit="unit", leave=False)

    # --------------------------------------------------------------- main
    def run_category(self, category: str) -> dict:
        cfg = self.cfg
        bench = cfg["benchmark"]
        proto = PROTOCOLS[bench]
        out_dir = self.output_root / bench / category
        chash = config_hash(cfg)
        if is_complete(out_dir):                    # never overwrite completed results
            done = json.loads((out_dir / COMPLETE_MARKER).read_text())
            if done.get("config_hash") != chash:
                raise RuntimeError(f"{out_dir} holds a COMPLETED result with config hash "
                                   f"{done.get('config_hash')} != current {chash}. Use a new experiment name.")
            log.info("skip %s/%s: already complete (%s)", bench, category, out_dir)
            return summary_row(json.loads((out_dir / "metadata.json").read_text()),
                               json.loads((out_dir / "metrics.json").read_text())) | {"skipped": True}
        if out_dir.exists() and any(out_dir.iterdir()):   # partial result of a crashed run: keep, do not delete
            archived = out_dir.with_name(f"{category}__archived_{time.strftime('%Y%m%d-%H%M%S')}")
            out_dir.rename(archived)
            log.warning("previous run without COMPLETE.json (crashed or pre-marker pilot) moved to %s", archived)
        out_dir.mkdir(parents=True, exist_ok=True)
        if getattr(self, "_monitor", None):
            self._monitor.stop()
        mon = self._monitor = ResourceMonitor(float(cfg.get("runtime", {}).get("monitor_interval_s", 0.5))).start()
        cuda_start = cuda_memory_snapshot()
        eval_cfg = cfg.get("evaluation", {})
        aupro_limits = list(eval_cfg.get("aupro_fpr_limits", proto["aupro_fpr_limits"]))
        log.info("=== %s | %s/%s | device=%s ===", self.name, bench, category, self.device)

        index: CategoryIndex = self.registry.load(bench, category)
        if index.issues:
            raise RuntimeError(f"{bench}/{category} has indexing issues; run inspect_dataset.py first.")
        train = index.by_split(proto["train_split"])
        val = index.by_split(proto["val_split"]) if proto["val_split"] else []
        test = index.by_split(proto["test_split"])
        self._check_protocol(train, val, test, proto)
        limit = cfg.get("debug", {}).get("max_images_per_split")
        if limit:   # DEBUG / verification only; never for reported results
            train, val, test = (_evenly_spaced(x, limit) for x in (train, val, test))

        set_seed(self.seed)
        view = build_view(cfg["input"])
        mcfg = PatchCoreConfig.from_dict(cfg["model"])
        cuda_reset_peak()
        ckpt_path = self.checkpoint_root / bench / f"{category}.pt"

        # ---------------- fit (or reuse a memory bank built with the identical config)
        mon.begin("fit")
        if self.reuse_checkpoint and ckpt_path.is_file():
            model = PatchCore.load(ckpt_path, self.device, pre_trained=mcfg.pre_trained)
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)["extra"]
            if saved.get("config_hash") != chash or saved.get("input") != view.describe() \
                    or model.config.to_dict() != mcfg.to_dict() or saved.get("debug_limit") != limit:
                raise RuntimeError(f"checkpoint {ckpt_path} was built with a different configuration")
            if saved.get("device_type") != torch.device(self.device).type:
                raise RuntimeError(f"checkpoint {ckpt_path} was built on {saved.get('device_type')}, "
                                   f"not {self.device}; refusing to mix devices in one experiment")
            fit = FitReport(**saved["fit"])
            t_fit, fit_peak_rss, fit_peak_cuda = {"seconds": 0.0, "reused_checkpoint": str(ckpt_path)}, None, None
            log.info("reusing memory bank from %s (%d entries)", ckpt_path, model.memory_bank_size)
        else:
            model = PatchCore(mcfg, self.device, coreset_impl=self.coreset_impl)
            shapes = [s for r in train for s in view.unit_shapes(*image_size(r.image_path)[::-1])]
            bar = self._bar(len(shapes), f"{category} fit")
            with timed() as t_fit:
                fit = model.fit(lambda: _train_batches(train, view, self.batch_size), shapes, seed=self.seed,
                                progress=(bar.update if bar else None))
            if bar:
                bar.close()
            fit_peak_rss, fit_peak_cuda = process_peak_rss_mb(), cuda_peak_mb()
            log.info("fit: %d units, %d patches -> %d candidates -> memory bank %d (%.1fs)",
                     fit.n_units, fit.n_patches_total, fit.n_candidates, fit.memory_bank_size, t_fit["seconds"])
            if cfg.get("save_checkpoint", True) or self.fit_only:
                if ckpt_path.is_file():            # never overwrite an earlier memory bank
                    old = ckpt_path.with_name(f"{category}__archived_{time.strftime('%Y%m%d-%H%M%S')}.pt")
                    ckpt_path.rename(old)
                    log.warning("existing checkpoint moved to %s", old)
                model.save(ckpt_path, extra={"fit": asdict(fit), "input": view.describe(), "seed": self.seed,
                                             "debug_limit": limit, "config_hash": chash,
                                             "device_type": torch.device(self.device).type})
        if self.fit_only:
            mon.end()
            mon.stop()
            return {"experiment": self.name, "benchmark": bench, "category": category,
                    "memory_bank_size": fit.memory_bank_size, "fit_s": t_fit["seconds"],
                    "checkpoint": str(ckpt_path)}

        # ---------------- validation (normal only)
        mon.begin("validation")
        modes = view.map_modes
        val_rows, val_pix = [], {m: RunningStats() for m in modes}
        cuda_reset_peak()
        for rec, img, _ in _prefetch(val):
            pred = predict_image(model, view, img, self.batch_size)
            val_rows.append({"filename": rec.filename, "score": pred.score})
            for m in modes:
                val_pix[m].add(pred.maps[m])
        k = float(eval_cfg.get("val_threshold_k", 3.0))
        val_scores = np.array([r["score"] for r in val_rows]) if val_rows else np.array([])

        # ---------------- test inference
        # full-resolution map cache: $QARS_SCRATCH_ROOT (local VM disk on Colab), never Drive results
        scratch = os.environ.get("QARS_SCRATCH_ROOT")
        cache_dir = (Path(scratch) / "map_cache" / self.name / bench / category) if scratch \
            else out_dir / "_map_cache"
        stores = {m: MapStore(cache_dir / m if eval_cfg.get("map_cache", "memory") == "disk"
                              else None) for m in modes}
        rows, tile_rows = [], []
        bar = self._bar(len(test), f"{category} test")
        cuda_reset_peak()
        mon.begin("test_inference")
        model.reset_timers()
        t_infer_total = time.perf_counter()
        for rec, img, t_load in _prefetch(test):
            with timed() as t_pred:
                pred = predict_image(model, view, img, self.batch_size)
            for m in modes:
                stores[m].append(pred.maps[m])
            h, w = img.shape[:2]
            rows.append({"filename": rec.filename, "sample_id": rec.sample_id, "split": rec.split,
                         "defect_type": rec.defect_type, "condition": rec.condition, "label": rec.label,
                         "score": pred.score, "image_h": h, "image_w": w, "n_units": len(pred.unit_scores),
                         "unit_score_max": max(pred.unit_scores), "inference_s": t_pred["seconds"],
                         "load_s": t_load, "image_path": rec.image_path.relative_to(self.registry.root).as_posix()})
            if isinstance(view, TileView) and not any(r["image_h"] == h and r["image_w"] == w for r in tile_rows):
                tile_rows.extend({"image_h": h, "image_w": w, **t.to_dict()} for t in view.tiles(h, w))
            if bar:
                bar.update(1)
        if bar:
            bar.close()
        t_infer_total = time.perf_counter() - t_infer_total
        knn = dict(model.timers)
        infer_peak_cuda = cuda_peak_mb()
        mon.begin("evaluation")
        df = pd.DataFrame(rows)

        # ---------------- thresholds
        thr_img = {"oracle_f1_test": f1_optimal_threshold(df["label"], df["score"])}
        if len(val_scores):
            thr_img = {"val_mean_plus_3std": float(val_scores.mean() + k * val_scores.std()), **thr_img}

        # ---------------- metrics + figures (map cache always removed afterwards)
        try:
            metrics = self._evaluate(df, test, stores, modes, aupro_limits, thr_img, val_pix, k, proto,
                                     eval_cfg)
            metrics.update({"benchmark": bench, "category": category, "experiment": self.name,
                            "primary_map_mode": modes[0], "aupro_fpr_limits": aupro_limits})
            if eval_cfg.get("figures", True):
                self._figures(df, test, stores, modes[0], metrics, val_scores, out_dir, proto)
        finally:
            for s in stores.values():
                s.cleanup()
            shutil.rmtree(cache_dir, ignore_errors=True)

        # ---------------- write
        mon.end()
        mon.stop()
        resources = mon.summary()
        meta = {
            "experiment": self.name, "benchmark": bench, "category": category, "config_hash": chash,
            "protocol": proto, "seed": self.seed, "device": self.device, "precision": self.precision,
            "cuda_memory_snapshot": {"start": cuda_start, "end": cuda_memory_snapshot()},
            "input": view.describe(), "model": mcfg.to_dict(),
            "config_resolved": cfg,
            "data": {"n_train": len(train), "n_val": len(val), "n_test": len(test),
                     "train_conditions": sorted({r.condition for r in train if r.condition}),
                     "debug_limit": limit},
            "fit": asdict(fit),
            "timing_s": {"fit_total": t_fit["seconds"], "fit_reused_checkpoint": t_fit.get("reused_checkpoint"),
                         "feature_extraction": fit.feature_extraction_s,
                         "coreset": fit.coreset_s, "test_inference_total": t_infer_total,
                         "test_inference_per_image_mean": float(df["inference_s"].mean()),
                         "test_inference_per_image_median": float(df["inference_s"].median()),
                         "image_load_per_image_mean": float(df["load_s"].mean()),
                         "test_knn_search_total": knn["knn_s"], "test_knn_calls": knn["knn_calls"],
                         "test_knn_search_per_image_mean": knn["knn_s"] / max(1, len(df))},
            "runtime": {"device": self.device, "torch_num_threads": torch.get_num_threads(),
                        "torch_num_interop_threads": torch.get_num_interop_threads(),
                        "batch_size": self.batch_size, "coreset_impl": self.coreset_impl,
                        "runtime_overlay": self.runtime_overlay,
                        "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                               "CUDA_VISIBLE_DEVICES")},
                        "cuda_initialized": bool(torch.cuda.is_initialized())},
            "resources": resources,
            "memory_mb": {"process_peak_rss_after_fit": fit_peak_rss,
                          "process_peak_rss_end": process_peak_rss_mb(),
                          "cuda_peak_fit": fit_peak_cuda, "cuda_peak_inference": infer_peak_cuda,
                          "memory_bank": fit.memory_bank_mb},
            "environment": collect_environment(PROJECT_ROOT),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with open(out_dir / "config_resolved.yaml", "w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)
        _dump_json(meta, out_dir / "metadata.json")
        _dump_json(metrics, out_dir / "metrics.json")
        df.to_csv(out_dir / "per_image.csv", index=False)
        if val_rows:
            pd.DataFrame(val_rows).to_csv(out_dir / "validation_scores.csv", index=False)
        if tile_rows:
            pd.DataFrame(tile_rows).to_csv(out_dir / "tiles.csv", index=False)
        summary = summary_row(meta, metrics)
        # marker written LAST: its presence means every output above is complete
        _dump_json({"config_hash": chash, "finished_at": meta["finished_at"], "device": self.device,
                    "files": sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file())},
                   out_dir / COMPLETE_MARKER)
        log.info("result: %s", json.dumps(summary))
        return summary

    # --------------------------------------------------------------- checks
    @staticmethod
    def _check_protocol(train, val, test, proto) -> None:
        if not train:
            raise RuntimeError("no training images")
        if any(r.label != 0 for r in train + val):
            raise RuntimeError("training/validation must contain only verified-normal images")
        cond = proto["train_condition"]
        if cond and any(r.condition != cond for r in train + val):
            raise RuntimeError(f"training/validation must use '{cond}' condition only")
        if any(r.label is None for r in test):
            raise RuntimeError("test split contains unlabeled samples; refusing to compute metrics")
        if any(r.split.startswith("test_private") for r in train + val + test):
            raise RuntimeError("private test splits must never be used")

    # --------------------------------------------------------------- evaluation
    def _groups(self, rec: SampleRecord, field: Optional[str]) -> list[str]:
        groups = ["all"]
        if field == "condition" and rec.condition:
            groups += [f"condition={rec.condition}",
                       "seen_lighting" if rec.condition == SEEN_CONDITION else "unseen_lighting"]
        return groups

    def _evaluate(self, df, test, stores, modes, limits, thr_img, val_pix, k, proto, eval_cfg) -> dict:
        labels = df["label"].to_numpy().astype(int)
        scores = df["score"].to_numpy()
        img_field = proto["image_group_field"]

        # image level
        image: dict = {}
        groups_img: dict[str, np.ndarray] = {"all": np.ones(len(df), bool)}
        if img_field == "defect_type":
            for d in sorted(df.loc[df["label"] == 1, "defect_type"].unique()):
                groups_img[f"defect={d}"] = ((df["label"] == 0) | (df["defect_type"] == d)).to_numpy()
        elif img_field == "condition":
            for c in sorted(df["condition"].dropna().unique()):
                groups_img[f"condition={c}"] = (df["condition"] == c).to_numpy()
            groups_img["seen_lighting"] = (df["condition"] == SEEN_CONDITION).to_numpy()
            groups_img["unseen_lighting"] = (df["condition"] != SEEN_CONDITION).to_numpy()
        conf_img: dict = {name: {} for name, t in thr_img.items() if t is not None}
        for g, sel in groups_img.items():
            image[g] = {"image_auroc": image_auroc(labels[sel], scores[sel]),
                        "n_normal": int((labels[sel] == 0).sum()), "n_anomalous": int((labels[sel] == 1).sum())}
            for name in conf_img:
                conf_img[name][g] = confusion_at_threshold(labels[sel], scores[sel], thr_img[name])

        # pixel level (streamed)
        size_bins = {n: tuple(float(x) for x in v) for n, v in
                     eval_cfg.get("region_size_bins_px", {}).items()}
        num_bins = int(eval_cfg.get("num_bins", 2 ** 15))
        pixel, conf_pix, thr_pix_all = {}, {}, {}
        for m in modes:
            st = stores[m]
            accs: dict[str, PixelCurveAccumulator] = {}
            pthr = {}
            if val_pix[m].n:
                pthr["val_mean_plus_3std"] = val_pix[m].mean + k * val_pix[m].std
            pconfs: dict[str, dict[str, PixelConfusion]] = {n: {} for n in pthr}
            for i, rec in enumerate(test):
                amap, gt = st[i], load_mask(rec)
                for g in self._groups(rec, proto["pixel_group_field"]):
                    if g not in accs:
                        accs[g] = PixelCurveAccumulator(st.min, st.max, num_bins, size_bins)
                        for n in pthr:
                            pconfs[n][g] = PixelConfusion(pthr[n])
                    accs[g].add(amap, gt)
                    for n in pthr:
                        pconfs[n][g].add(amap, gt)
            pixel[m] = {}
            for g, acc in accs.items():
                entry = {"pixel_auroc": acc.pixel_auroc(), "n_images": acc.n_images, "n_regions": acc.n_regions}
                for lim in limits:
                    entry[f"aupro@{lim:g}"] = acc.aupro(lim)
                    if size_bins:
                        entry[f"aupro_by_region_size@{lim:g}"] = acc.aupro_by_size(lim)
                pixel[m][g] = entry
            oracle = accs["all"].f1_optimal_pixel_threshold()
            pthr_all = dict(pthr)
            if oracle:
                pthr_all["oracle_f1_test"] = oracle["threshold"]
                pixel[m]["all"]["oracle_f1_test_pixel_f1"] = oracle["f1"]
            thr_pix_all[m] = pthr_all
            conf_pix[m] = {n: {g: c.to_dict() for g, c in d.items()} for n, d in pconfs.items()}
            pixel[m]["_val_pixel_stats"] = val_pix[m].to_dict() if val_pix[m].n else None

        return {"image": image, "pixel": pixel,
                "thresholds": {"image": thr_img, "pixel": thr_pix_all, "val_threshold_k": k},
                "confusion": {"image": conf_img, "pixel": conf_pix},
                "notes": ["oracle_f1_test thresholds are selected on test labels: optimistic, not deployable.",
                          "Pixel metrics at original image resolution; binned with num_bins="
                          f"{num_bins} equal-width bins between global map min and max."]}

    # --------------------------------------------------------------- figures
    def _figures(self, df, test, stores, mode, metrics, val_scores, out_dir, proto) -> None:
        fig_dir = out_dir / "figures"
        st = stores[mode]
        cat = metrics["category"]
        save_score_histogram(df["score"].to_numpy(), df["label"].to_numpy().astype(int),
                             metrics["thresholds"]["image"], fig_dir / "image_score_hist.png",
                             f"{metrics['benchmark']}/{cat} image scores",
                             val_scores if len(val_scores) else None)
        thr = metrics["thresholds"]["pixel"].get(mode, {})
        name = "val_mean_plus_3std" if "val_mean_plus_3std" in thr else "oracle_f1_test"
        vmin, vmax = st.min, float(np.percentile([st[i].max() for i in range(len(st))], 90))

        field = "condition" if proto["image_group_field"] == "condition" else "defect_type"
        picks: list[int] = []
        for key, g in df.groupby(field, sort=True):
            anom, norm = g[g["label"] == 1], g[g["label"] == 0]
            if len(anom):
                picks.append(int(anom["score"].idxmax()))
            if field == "condition" and len(norm):
                picks.append(int(norm["score"].idxmax()))
        if field == "defect_type":
            norm = df[df["label"] == 0]
            picks += [int(i) for i in norm.sort_values("score", ascending=False).index[:2]]
        for chunk_i in range(0, len(picks), 6):
            ex = []
            for i in picks[chunk_i:chunk_i + 6]:
                r = df.loc[i]
                rec = test[i]
                mask = load_mask(rec)
                ex.append({"image": load_image(rec.image_path, "RGB"), "mask": mask if mask.any() else None,
                           "amap": st[i],
                           "title": f"{r['filename']} [{r[field]}] label={r['label']} score={r['score']:.3f}"})
            save_examples(ex, fig_dir / f"examples_{chunk_i // 6:02d}.png", vmin, vmax,
                          thr.get(name), name, title=f"{metrics['benchmark']}/{cat} ({mode} map)")


# ================================================================ outputs
def summary_row(meta: dict, metrics: dict) -> dict:
    m = metrics["primary_map_mode"]
    lim = metrics["aupro_fpr_limits"][0]
    px = metrics["pixel"][m]["all"]
    return {
        "experiment": meta["experiment"], "benchmark": meta["benchmark"], "category": meta["category"],
        "input": json.dumps(meta["input"]), "map_mode": m,
        "image_auroc": metrics["image"]["all"]["image_auroc"],
        "pixel_auroc": px["pixel_auroc"], f"aupro@{lim:g}": px[f"aupro@{lim:g}"],
        "memory_bank_size": meta["fit"]["memory_bank_size"],
        "fit_s": meta["timing_s"]["fit_total"],
        "infer_s_per_image": meta["timing_s"]["test_inference_per_image_mean"],
        "peak_rss_mb": meta["memory_mb"]["process_peak_rss_end"],
        "cuda_peak_mb": meta["memory_mb"]["cuda_peak_inference"],
        "device": meta["device"], "seed": meta["seed"], "config_hash": meta.get("config_hash"),
    }


def _dump_json(obj, path: Path) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, Path):
            return o.as_posix()
        if isinstance(o, tuple):
            return list(o)
        raise TypeError(type(o))

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=default)
