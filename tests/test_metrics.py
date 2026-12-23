import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.evaluation.metrics import (
    PixelConfusion,
    PixelCurveAccumulator,
    RunningStats,
    confusion_at_threshold,
    f1_optimal_threshold,
    image_auroc,
    label_regions,
    trapezoid_up_to,
)


# ------------------------------------------------------------------ exact references
def exact_aupro(maps, masks, limit):
    """Brute-force reference: every unique score is a threshold (pred = score >= t)."""
    scores = np.concatenate([m.ravel() for m in maps])
    thresholds = np.unique(scores)[::-1]
    regions = []
    for m, g in zip(maps, masks):
        lab, n = label_regions(g)
        regions += [m[lab == i] for i in range(1, n + 1)]
    neg = np.concatenate([m[~g] for m, g in zip(maps, masks)])
    fpr = [0.0] + [(neg >= t).mean() for t in thresholds]
    pro = [0.0] + [np.mean([(r >= t).mean() for r in regions]) for t in thresholds]
    return trapezoid_up_to(np.array(fpr), np.array(pro), limit) / limit


def make_data(seed=0, n=6, size=48):
    rng = np.random.default_rng(seed)
    maps, masks = [], []
    for i in range(n):
        g = np.zeros((size, size), bool)
        if i % 2:
            y, x = rng.integers(4, size - 14, 2)
            g[y:y + rng.integers(3, 10), x:x + rng.integers(3, 10)] = True
            g[2, 2] = True                         # a 1-pixel region
        m = rng.normal(0, 1, (size, size)) + 2.0 * g + rng.normal(0, 0.5) * g
        maps.append(m.astype(np.float32))
        masks.append(g)
    return maps, masks


def accumulate(maps, masks, bins=2 ** 15, size_bins=None):
    acc = PixelCurveAccumulator(min(m.min() for m in maps), max(m.max() for m in maps), bins, size_bins)
    for m, g in zip(maps, masks):
        acc.add(m, g)
    return acc


# ------------------------------------------------------------------ image level
def test_image_auroc():
    assert image_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert image_auroc([0, 0], [0.1, 0.2]) is None


def test_confusion_and_oracle_threshold():
    labels, scores = [0, 0, 1, 1, 1], [0.1, 0.6, 0.5, 0.7, 0.9]
    cm = confusion_at_threshold(labels, scores, 0.55)
    assert (cm["tn"], cm["fp"], cm["fn"], cm["tp"]) == (1, 1, 1, 2)
    assert cm["fpr"] == 0.5 and abs(cm["tpr"] - 2 / 3) < 1e-12
    t = f1_optimal_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert confusion_at_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], t)["f1"] == 1.0


# ------------------------------------------------------------------ helpers
def test_trapezoid_interpolates_at_limit():
    x, y = np.array([0.0, 0.2, 0.4]), np.array([0.0, 1.0, 1.0])
    assert trapezoid_up_to(x, y, 0.3) == pytest.approx(0.1 + 0.1)
    assert trapezoid_up_to(x, y, 1.0) == pytest.approx(0.1 + 0.2)


def test_eight_connectivity():
    g = np.zeros((5, 5), bool)
    g[1, 1] = g[2, 2] = True                       # diagonal neighbours
    assert label_regions(g)[1] == 1


# ------------------------------------------------------------------ pixel level vs exact
def test_pixel_auroc_matches_sklearn():
    maps, masks = make_data()
    acc = accumulate(maps, masks)
    ref = roc_auc_score(np.concatenate([g.ravel() for g in masks]), np.concatenate([m.ravel() for m in maps]))
    assert acc.pixel_auroc() == pytest.approx(ref, abs=1e-4)


@pytest.mark.parametrize("limit", [0.05, 0.3])
def test_aupro_matches_exact_reference(limit):
    maps, masks = make_data(seed=1)
    assert accumulate(maps, masks).aupro(limit) == pytest.approx(exact_aupro(maps, masks, limit), abs=2e-3)


def test_perfect_and_inverted_maps():
    _, masks = make_data(seed=2)
    perfect = [g.astype(np.float32) for g in masks]
    acc = accumulate(perfect, masks)
    assert acc.pixel_auroc() == pytest.approx(1.0)
    assert acc.aupro(0.3) == pytest.approx(1.0, abs=1e-6)
    inverted = accumulate([1 - p for p in perfect], masks)
    assert inverted.aupro(0.3) == pytest.approx(0.0, abs=1e-6)


def test_size_stratified_aupro():
    g = np.zeros((64, 64), bool)
    g[2:4, 2:4] = True                             # small region, 4 px
    g[30:50, 30:50] = True                         # large region, 400 px
    amap = np.full((64, 64), 0.5, np.float32)
    amap[30:50, 30:50] = 1.0                       # only the large region is detected
    amap[2:4, 2:4] = 0.0                           # small region scored below every normal pixel
    acc = accumulate([amap, np.full((64, 64), 0.5, np.float32)], [g, np.zeros_like(g)],
                     size_bins={"small": (0, 100), "large": (100, 1e9)})
    by = acc.aupro_by_size(0.3)
    assert by["large"]["aupro"] == pytest.approx(1.0) and by["large"]["n_regions"] == 1
    assert by["small"]["aupro"] == pytest.approx(0.0) and by["small"]["n_regions"] == 1


def test_no_anomalies_gives_none():
    acc = accumulate([np.random.rand(8, 8)], [np.zeros((8, 8), bool)])
    assert acc.pixel_auroc() is None and acc.aupro(0.3) is None


def test_pixel_confusion_and_oracle():
    maps, masks = make_data(seed=3)
    pc = PixelConfusion(1.0)
    for m, g in zip(maps, masks):
        pc.add(m, g)
    allm, allg = np.concatenate([m.ravel() for m in maps]), np.concatenate([g.ravel() for g in masks])
    assert pc.tp == int(((allm >= 1.0) & allg).sum()) and pc.fp == int(((allm >= 1.0) & ~allg).sum())
    o = accumulate(maps, masks).f1_optimal_pixel_threshold()
    assert 0 < o["f1"] <= 1


def test_running_stats():
    rng = np.random.default_rng(0)
    chunks = [rng.normal(3, 2, rng.integers(10, 1000)) for _ in range(7)]
    rs = RunningStats()
    for c in chunks:
        rs.add(c)
    allv = np.concatenate(chunks)
    assert rs.mean == pytest.approx(allv.mean()) and rs.std == pytest.approx(allv.std())
    assert rs.max == allv.max()
