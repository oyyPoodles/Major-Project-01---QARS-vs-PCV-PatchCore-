"""PatchCore baseline (Roth et al., "Towards Total Recall in Industrial Anomaly
Detection", CVPR 2022): ESTABLISHED published method.

The core model is Anomalib's ``PatchcoreModel`` used unchanged:
* frozen ImageNet backbone (default Wide-ResNet-50-2), features of layer2+layer3;
* local neighbourhood aggregation (3x3 average pooling), layer3 upsampled to the
  layer2 grid and concatenated (1536-d patch features for WRN-50-2);
* greedy k-center coreset on randomly projected features (Anomalib ``KCenterGreedy``);
* patch score = distance to nearest memory-bank feature; image score = the
  paper's re-weighted maximum patch score using ``num_neighbors`` (b = 9);
* anomaly map = patch scores upsampled to the input size + Gaussian blur (sigma 4).

Project-specific wrapper (documented deviation, needed for computational feasibility):
Anomalib keeps *every* training patch in memory before coreset selection. For
high-resolution MVTec AD 2 inputs this is infeasible (e.g. tiled ``can``:
~30 M patches x 1536 dims ~ 186 GB). :meth:`PatchCore.fit` therefore streams
features and, if ``max_candidate_patches`` is set, keeps a seeded, uniformly
random, per-unit-stratified subset of patches as coreset *candidates*; the
k-center-greedy coreset (``coreset_sampling_ratio`` of the candidates) is then
selected by Anomalib's sampler. With ``max_candidate_patches=None`` this is
exactly the published procedure.

Known differences from the original paper's reference code (inherited from
Anomalib): no channel-wise adaptive pooling of the 1536-d features to 1024-d;
nearest-neighbour upsampling of patch scores before the Gaussian blur.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Sequence

import numpy as np
import torch

log = logging.getLogger(__name__)


@dataclass
class PatchCoreConfig:
    backbone: str = "wide_resnet50_2.tv_in1k"   # torchvision ImageNet weights (paper)
    layers: tuple[str, ...] = ("layer2", "layer3")
    pre_trained: bool = True
    coreset_sampling_ratio: float = 0.1
    num_neighbors: int = 9
    max_candidate_patches: Optional[int] = None   # None = all training patches (paper)

    @classmethod
    def from_dict(cls, d: dict) -> "PatchCoreConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "layers" in known:
            known["layers"] = tuple(known["layers"])
        return cls(**known)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["layers"] = list(self.layers)
        return d


@dataclass
class FitReport:
    n_units: int = 0
    n_patches_total: int = 0
    n_candidates: int = 0
    patches_per_unit_kept: Optional[int] = None
    feature_grid_hw: Optional[list[int]] = None
    feature_dim: int = 0
    memory_bank_size: int = 0
    memory_bank_mb: float = 0.0
    effective_sampling_ratio: float = 0.0
    feature_extraction_s: float = 0.0
    coreset_s: float = 0.0
    extra: dict = field(default_factory=dict)


class PatchCore:
    """Thin, streaming wrapper around Anomalib's PatchcoreModel."""

    def __init__(self, config: PatchCoreConfig, device: str = "cpu", coreset_impl: str = "anomalib") -> None:
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel

        from src.models.coreset import CORESET_IMPLS

        if coreset_impl not in CORESET_IMPLS:
            raise ValueError(f"unknown coreset_impl {coreset_impl!r}; choose from {CORESET_IMPLS}")
        self.config = config
        self.device = torch.device(device)
        self.coreset_impl = coreset_impl            # runtime back-end; see src/models/coreset.py
        self.model = PatchcoreModel(
            layers=list(config.layers),
            backbone=config.backbone,
            pre_trained=config.pre_trained,
            num_neighbors=config.num_neighbors,
        ).to(self.device).eval()
        self._grid_cache: dict[tuple[int, int], tuple[int, int]] = {}
        self.timers = {"knn_s": 0.0, "knn_calls": 0}
        self._wrap_knn()

    def _wrap_knn(self) -> None:
        """Time Anomalib's nearest-neighbour search (instance-level wrapper, behaviour unchanged)."""
        inner = self.model.nearest_neighbors
        timers, dev = self.timers, self.device

        def timed_nearest_neighbors(embedding, n_neighbors):
            t0 = time.perf_counter()
            out = inner(embedding, n_neighbors)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            timers["knn_s"] += time.perf_counter() - t0
            timers["knn_calls"] += 1
            return out

        self.model.nearest_neighbors = timed_nearest_neighbors

    def reset_timers(self) -> None:
        self.timers.update(knn_s=0.0, knn_calls=0)

    # ----------------------------------------------------------- features
    @torch.no_grad()
    def embed(self, batch: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """(B,3,H,W) -> patch features (B, h*w, D) and the feature grid (h, w)."""
        m = self.model
        feats = m.feature_extractor(batch.to(self.device))
        feats = {k: m.feature_pooler(v) for k, v in feats.items()}
        emb = m.generate_embedding(feats)
        b, d, h, w = emb.shape
        return emb.permute(0, 2, 3, 1).reshape(b, h * w, d), (h, w)

    @torch.no_grad()
    def feature_grid(self, height: int, width: int) -> tuple[int, int]:
        key = (height, width)
        if key not in self._grid_cache:
            _, hw = self.embed(torch.zeros(1, 3, height, width))
            self._grid_cache[key] = hw
        return self._grid_cache[key]

    # ----------------------------------------------------------- training
    def extract_candidates(self, unit_batches: Callable[[], Iterator[torch.Tensor]],
            unit_shapes: Sequence[tuple[int, int]], seed: int = 0,
            progress: Optional[Callable[[int], None]] = None) -> tuple[torch.Tensor, FitReport]:
        """Coreset CANDIDATES from normal training units (first half of :meth:`fit`).

        ``unit_batches`` yields (B,3,h,w) tensors in the same order as
        ``unit_shapes`` (one entry per unit: a resized image or a tile).
        """
        cfg = self.config
        rep = FitReport(n_units=len(unit_shapes))
        grids = [self.feature_grid(h, w) for h, w in unit_shapes]
        per_unit = [gh * gw for gh, gw in grids]
        rep.n_patches_total = int(sum(per_unit))
        rep.feature_grid_hw = list(grids[0]) if grids else None
        quota = None
        if cfg.max_candidate_patches and rep.n_patches_total > cfg.max_candidate_patches:
            quota = max(1, math.ceil(cfg.max_candidate_patches / max(1, len(unit_shapes))))
            rep.patches_per_unit_kept = quota
        keep = [min(quota, n) if quota else n for n in per_unit]
        rep.n_candidates = int(sum(keep))

        gen = torch.Generator().manual_seed(seed)
        candidates: Optional[torch.Tensor] = None
        cursor, unit_i = 0, 0
        t0 = time.perf_counter()
        for batch in unit_batches():
            emb, _ = self.embed(batch)
            emb = emb.cpu()
            if candidates is None:
                rep.feature_dim = emb.shape[-1]
                candidates = torch.empty((rep.n_candidates, rep.feature_dim), dtype=torch.float32)
            for b in range(emb.shape[0]):
                if unit_i >= len(keep):
                    raise RuntimeError(f"unit stream mismatch: more than {len(keep)} units yielded")
                n_keep = keep[unit_i]
                rows = emb[b]
                if n_keep < rows.shape[0]:
                    rows = rows[torch.randperm(rows.shape[0], generator=gen)[:n_keep]]
                candidates[cursor:cursor + n_keep] = rows
                cursor += n_keep
                unit_i += 1
            if progress:
                progress(emb.shape[0])
        if unit_i != len(unit_shapes) or cursor != rep.n_candidates:
            raise RuntimeError(f"unit stream mismatch: {unit_i}/{len(unit_shapes)} units, "
                               f"{cursor}/{rep.n_candidates} candidates")
        rep.feature_extraction_s = time.perf_counter() - t0
        return candidates, rep

    def fit(self, unit_batches: Callable[[], Iterator[torch.Tensor]],
            unit_shapes: Sequence[tuple[int, int]], seed: int = 0,
            progress: Optional[Callable[[int], None]] = None) -> FitReport:
        """Build the memory bank from normal training units: candidates, then coreset.

        ``unit_batches`` yields (B,3,h,w) tensors in the same order as
        ``unit_shapes`` (one entry per unit: a resized image or a tile).
        """
        cfg = self.config
        candidates, rep = self.extract_candidates(unit_batches, unit_shapes, seed, progress)

        t0 = time.perf_counter()
        bank, rep.extra["coreset_device"] = self._coreset(candidates, cfg.coreset_sampling_ratio, self.device,
                                                          self.coreset_impl)
        rep.extra["coreset_impl"] = self.coreset_impl
        self.set_memory_bank(bank)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        rep.coreset_s = time.perf_counter() - t0
        del candidates
        rep.memory_bank_size = int(self.model.memory_bank.shape[0])
        rep.memory_bank_mb = self.model.memory_bank.numel() * 4 / 2 ** 20
        rep.effective_sampling_ratio = rep.memory_bank_size / max(1, rep.n_patches_total)
        return rep

    @staticmethod
    def _coreset(candidates: torch.Tensor, ratio: float, device: torch.device | str = "cpu",
                 impl: str = "anomalib") -> tuple[torch.Tensor, str]:
        """k-center-greedy coreset (src/models/coreset.py back-end ``impl``). Runs on ``device``
        (GPU on Colab); falls back to CPU if the candidates do not fit in GPU memory.
        Returns (bank, device used).

        Note: CPU and CUDA runs are not bitwise identical (device-specific RNG for the
        random start index, cuBLAS reductions); the device is recorded in the fit report."""
        from src.models.coreset import select_coreset

        if ratio >= 1.0:
            return candidates.clone(), "none (ratio>=1)"
        device = torch.device(device)
        if device.type == "cuda":
            try:
                on_dev = candidates.to(device)
                bank = select_coreset(on_dev, ratio, impl)
                del on_dev
                return bank, "cuda"
            except torch.cuda.OutOfMemoryError:
                log.warning("coreset candidates do not fit in GPU memory; falling back to CPU")
                torch.cuda.empty_cache()
        return select_coreset(candidates, ratio, impl), "cpu"

    def set_memory_bank(self, bank: torch.Tensor) -> None:
        self.model.memory_bank = bank.to(self.device, dtype=torch.float32).contiguous()

    @property
    def memory_bank_size(self) -> int:
        return int(self.model.memory_bank.shape[0])

    # ----------------------------------------------------------- inference
    @torch.no_grad()
    def predict(self, batch: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """(B,3,h,w) -> image scores (B,) and anomaly maps (B,h,w) at input size."""
        out = self.model(batch.to(self.device))
        scores = out.pred_score.detach().float().cpu().numpy().reshape(-1)
        maps = out.anomaly_map.detach().float().cpu().numpy()[:, 0]
        return scores, maps

    # ----------------------------------------------------------- persistence
    def save(self, path: Path | str, extra: Optional[dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".partial")        # atomic: no half-written checkpoint
        torch.save({"memory_bank": self.model.memory_bank.cpu(), "config": self.config.to_dict(),
                    "extra": extra or {}}, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path | str, device: str = "cpu", pre_trained: Optional[bool] = None) -> "PatchCore":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = PatchCoreConfig.from_dict(ckpt["config"])
        if pre_trained is not None:
            cfg.pre_trained = pre_trained
        pc = cls(cfg, device)
        pc.set_memory_bank(ckpt["memory_bank"])
        return pc


def build_patchcore(config: dict | PatchCoreConfig, device: str = "cpu") -> PatchCore:
    if isinstance(config, dict):
        config = PatchCoreConfig.from_dict(config)
    return PatchCore(config, device)
