"""Anomaly-detection metrics: image AUROC, pixel AUROC, AUPRO, confusion matrices.

All metrics are established in the literature:

* Image / pixel AUROC: area under the ROC curve.
* AUPRO (Bergmann et al., MVTec AD): area under the per-region-overlap curve up
  to a false-positive-rate limit, normalised by that limit. Regions are the
  8-connected components of each ground-truth mask (as in the official MVTec
  evaluation code). FPR is computed over all ground-truth-normal pixels.
  Conventions: MVTec AD 1 -> limit 0.30; MVTec AD 2 paper -> limit 0.05.

Pixel metrics are computed in a streaming, *binned* way so full-resolution
MVTec AD 2 maps (~2-4.5 Mpx each) never have to be held and sorted at once.
Scores are quantised into ``num_bins`` equal-width bins between the global
min and max of the evaluated maps; thresholds are bin edges. With the default
32768 bins the deviation from the exact value is far below reported precision
(see tests/test_metrics.py, which compares against exact implementations).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy import ndimage
from sklearn.metrics import precision_recall_curve, roc_auc_score

DEFAULT_NUM_BINS = 2 ** 15
_STRUCT_8 = np.ones((3, 3), dtype=int)


# ============================================================== image level
def image_auroc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    labels = np.asarray(labels)
    if labels.size == 0 or np.unique(labels).size < 2:
        return None
    return float(roc_auc_score(labels, np.asarray(scores, dtype=np.float64)))


def confusion_at_threshold(labels: Sequence[int], scores: Sequence[float], threshold: float) -> dict:
    """Binary confusion matrix; prediction = anomalous iff score >= threshold."""
    y = np.asarray(labels).astype(bool)
    p = np.asarray(scores, dtype=np.float64) >= threshold
    return _confusion_dict(int((~y & ~p).sum()), int((~y & p).sum()),
                           int((y & ~p).sum()), int((y & p).sum()), threshold)


def _confusion_dict(tn: int, fp: int, fn: int, tp: int, threshold: float) -> dict:
    def div(a, b):
        return float(a / b) if b else None

    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and (precision + recall) > 0 else None)
    return {"threshold": float(threshold), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "tpr": recall, "fpr": div(fp, fp + tn), "precision": precision, "f1": f1}


def f1_optimal_threshold(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """Threshold maximising F1 ON THE GIVEN DATA. Using test data makes this an
    oracle (optimistic, not deployable); results must be labelled as such."""
    labels = np.asarray(labels)
    if np.unique(labels).size < 2:
        return None
    prec, rec, thr = precision_recall_curve(labels, np.asarray(scores, dtype=np.float64))
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


# ============================================================== curve helpers
def trapezoid_up_to(x: np.ndarray, y: np.ndarray, x_max: float) -> float:
    """Trapezoidal area under y(x) on [x[0], x_max]; x must be non-decreasing.

    If x_max falls between two points, y is linearly interpolated there
    (same rule as the official MVTec AD evaluation code)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    inside = x <= x_max
    xs, ys = x[inside], y[inside]
    beyond = np.nonzero(~inside)[0]
    if beyond.size and xs.size and xs[-1] < x_max:
        j = beyond[0]
        x0, y0, x1, y1 = x[j - 1], y[j - 1], x[j], y[j]
        y_at = y0 + (y1 - y0) * (x_max - x0) / (x1 - x0)
        xs, ys = np.append(xs, x_max), np.append(ys, y_at)
    if xs.size < 2:
        return 0.0
    return float(np.sum((xs[1:] - xs[:-1]) * (ys[1:] + ys[:-1]) / 2.0))


def label_regions(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected components of a boolean mask."""
    labels, n = ndimage.label(mask, structure=_STRUCT_8)
    return labels, int(n)


# ============================================================== pixel level
@dataclass
class PixelCurveAccumulator:
    """Streams (anomaly map, ground-truth mask) pairs into binned ROC/PRO statistics.

    ``size_bins`` optionally stratifies the PRO curve by ground-truth region area
    (pixels at evaluation resolution), e.g. {"small": (0, 1024), ...}; the FPR
    axis is shared, so each stratum yields its own AUPRO.
    """

    lo: float
    hi: float
    num_bins: int = DEFAULT_NUM_BINS
    size_bins: Optional[dict[str, tuple[float, float]]] = None
    neg: np.ndarray = field(init=False)
    pos: np.ndarray = field(init=False)
    pro_sum: np.ndarray = field(init=False)
    n_regions: int = field(init=False, default=0)
    n_images: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if not np.isfinite(self.lo) or not np.isfinite(self.hi):
            raise ValueError("lo/hi must be finite")
        if self.hi <= self.lo:
            self.hi = self.lo + 1e-6
        k = self.num_bins
        self.neg = np.zeros(k, dtype=np.int64)
        self.pos = np.zeros(k, dtype=np.int64)
        self.pro_sum = np.zeros(k, dtype=np.float64)
        self.size_bins = dict(self.size_bins or {})
        self.bin_pro_sum = {name: np.zeros(k, dtype=np.float64) for name in self.size_bins}
        self.bin_regions = {name: 0 for name in self.size_bins}

    def _index(self, values: np.ndarray) -> np.ndarray:
        scaled = (values.astype(np.float64) - self.lo) * (self.num_bins / (self.hi - self.lo))
        return np.clip(scaled, 0, self.num_bins - 1).astype(np.int64)

    def add(self, anomaly_map: np.ndarray, gt_mask: np.ndarray) -> None:
        if anomaly_map.shape != gt_mask.shape:
            raise ValueError(f"map {anomaly_map.shape} vs mask {gt_mask.shape}")
        gt = gt_mask.astype(bool)
        idx = self._index(anomaly_map)
        k = self.num_bins
        self.neg += np.bincount(idx[~gt], minlength=k)
        self.n_images += 1
        if not gt.any():
            return
        self.pos += np.bincount(idx[gt], minlength=k)
        labels, n = label_regions(gt)
        hist = np.bincount((labels[gt] - 1) * k + idx[gt], minlength=n * k).reshape(n, k)
        sizes = hist.sum(axis=1)
        above = np.cumsum(hist[:, ::-1], axis=1)[:, ::-1] / sizes[:, None]
        self.pro_sum += above.sum(axis=0)
        self.n_regions += n
        for name, (a_min, a_max) in self.size_bins.items():
            sel = (sizes >= a_min) & (sizes < a_max)
            if sel.any():
                self.bin_pro_sum[name] += above[sel].sum(axis=0)
                self.bin_regions[name] += int(sel.sum())

    # --- curves ordered by increasing FPR, starting at (0, 0)
    def _fpr(self) -> Optional[np.ndarray]:
        total = self.neg.sum()
        if total == 0:
            return None
        return np.concatenate([[0.0], (np.cumsum(self.neg[::-1]) / total)])

    def pixel_auroc(self) -> Optional[float]:
        fpr, total_pos = self._fpr(), self.pos.sum()
        if fpr is None or total_pos == 0:
            return None
        tpr = np.concatenate([[0.0], np.cumsum(self.pos[::-1]) / total_pos])
        return trapezoid_up_to(fpr, tpr, 1.0)

    def _aupro(self, pro_sum: np.ndarray, n_regions: int, limit: float) -> Optional[float]:
        fpr = self._fpr()
        if fpr is None or n_regions == 0:
            return None
        pro = np.concatenate([[0.0], pro_sum[::-1] / n_regions])
        return trapezoid_up_to(fpr, pro, limit) / limit

    def aupro(self, limit: float) -> Optional[float]:
        return self._aupro(self.pro_sum, self.n_regions, limit)

    def threshold_at_bin(self, k: int) -> float:
        return self.lo + k * (self.hi - self.lo) / self.num_bins

    def f1_optimal_pixel_threshold(self) -> Optional[dict]:
        """Bin-edge threshold maximising pixel F1 on the accumulated data (ORACLE
        when accumulated on test data; for reference/visualisation only)."""
        total_pos = self.pos.sum()
        if total_pos == 0:
            return None
        tp = np.cumsum(self.pos[::-1])[::-1].astype(np.float64)
        fp = np.cumsum(self.neg[::-1])[::-1].astype(np.float64)
        f1 = 2 * tp / np.clip(2 * tp + fp + (total_pos - tp), 1e-12, None)
        k = int(np.argmax(f1))
        return {"threshold": self.threshold_at_bin(k), "f1": float(f1[k])}

    def aupro_by_size(self, limit: float) -> dict[str, dict]:
        return {name: {"aupro": self._aupro(self.bin_pro_sum[name], self.bin_regions[name], limit),
                       "n_regions": self.bin_regions[name],
                       "area_range_px": list(self.size_bins[name])}
                for name in self.size_bins}


@dataclass
class PixelConfusion:
    """Exact pixel-level confusion counts at a fixed threshold (map >= threshold)."""

    threshold: float
    tn: int = 0
    fp: int = 0
    fn: int = 0
    tp: int = 0

    def add(self, anomaly_map: np.ndarray, gt_mask: np.ndarray) -> None:
        p = anomaly_map >= self.threshold
        g = gt_mask.astype(bool)
        self.tp += int((p & g).sum())
        self.fp += int((p & ~g).sum())
        self.fn += int((~p & g).sum())
        self.tn += int((~p & ~g).sum())

    def to_dict(self) -> dict:
        return _confusion_dict(self.tn, self.fp, self.fn, self.tp, self.threshold)


@dataclass
class RunningStats:
    """Streaming mean / std (Chan et al. parallel update), e.g. of validation pixels."""

    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    max: float = -np.inf

    def add(self, values: np.ndarray) -> None:
        v = np.asarray(values, dtype=np.float64).ravel()
        if v.size == 0:
            return
        nb, mb = v.size, float(v.mean())
        m2b = float(((v - mb) ** 2).sum())
        delta = mb - self.mean
        tot = self.n + nb
        self.mean += delta * nb / tot
        self.m2 += m2b + delta ** 2 * self.n * nb / tot
        self.n = tot
        self.max = max(self.max, float(v.max()))

    @property
    def std(self) -> float:
        return float(np.sqrt(self.m2 / self.n)) if self.n else float("nan")

    def to_dict(self) -> dict:
        return {"n": self.n, "mean": self.mean, "std": self.std, "max": self.max}
