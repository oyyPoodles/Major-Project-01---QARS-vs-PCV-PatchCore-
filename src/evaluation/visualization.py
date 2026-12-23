"""Anomaly-map and ground-truth vs. prediction figures (display only).

Large images are downscaled for display. Binary masks are downscaled with
area ("any pixel") semantics so tiny MVTec AD 2 defects stay visible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _display_size(h: int, w: int, max_side: int) -> tuple[int, int]:
    s = min(1.0, max_side / max(h, w))
    return max(1, int(round(h * s))), max(1, int(round(w * s)))


def _down_float(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    return F.interpolate(t, size=size, mode="area")[0, 0].numpy()


def _down_any(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return _down_float(mask.astype(np.float32), size) > 0


def save_examples(examples: Sequence[dict], out_path: Path, vmin: float, vmax: float,
                  pixel_threshold: Optional[float] = None, threshold_name: str = "",
                  max_side: int = 900, title: str = "") -> Path:
    """One row per example: image+GT | anomaly map | overlay | GT-vs-prediction.

    Each example dict: image (HxWx3 uint8), mask (HxW bool or None),
    amap (HxW float), title (str).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncol = 4 if pixel_threshold is not None else 3
    h0, w0 = examples[0]["image"].shape[:2]
    dh, dw = _display_size(h0, w0, max_side)
    panel_w = 3.2
    panel_h = max(1.0, panel_w * dh / dw) + 0.45
    fig, axes = plt.subplots(len(examples), ncol, figsize=(panel_w * ncol, panel_h * len(examples)),
                             squeeze=False)
    for row, ex in zip(axes, examples):
        h, w = ex["image"].shape[:2]
        size = _display_size(h, w, max_side)
        img = np.asarray(Image.fromarray(ex["image"]).resize((size[1], size[0]), Image.BILINEAR))
        amap = _down_float(ex["amap"], size)
        mask = ex.get("mask")
        mask_d = _down_any(mask, size) if mask is not None else None

        row[0].imshow(img)
        if mask_d is not None and mask_d.any():
            row[0].contour(mask_d, levels=[0.5], colors="red", linewidths=0.7)
        row[0].set_title(ex["title"], fontsize=7)
        row[1].imshow(amap, cmap="jet", vmin=vmin, vmax=vmax)
        row[1].set_title("anomaly map", fontsize=7)
        row[2].imshow(img)
        row[2].imshow(amap, cmap="jet", alpha=0.45, vmin=vmin, vmax=vmax)
        row[2].set_title("overlay", fontsize=7)
        if pixel_threshold is not None:
            g = mask if mask is not None else np.zeros(ex["amap"].shape, bool)
            p = ex["amap"] >= pixel_threshold
            err = np.zeros(size + (3,), dtype=np.float32) + 0.15
            err[_down_any(p & ~g, size)] = (1.0, 0.2, 0.2)      # FP red
            err[_down_any(~p & g, size)] = (0.25, 0.45, 1.0)    # FN blue
            err[_down_any(p & g, size)] = (0.2, 0.9, 0.2)       # TP green
            row[3].imshow(err)
            row[3].set_title(f"TP green / FP red / FN blue\n@{threshold_name}={pixel_threshold:.3g}",
                             fontsize=7)
        for ax in row:
            ax.set_axis_off()
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def save_score_histogram(scores: np.ndarray, labels: np.ndarray, thresholds: dict[str, float],
                         out_path: Path, title: str = "", val_scores: Optional[np.ndarray] = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.4))
    bins = np.linspace(min(scores.min(), *(val_scores if val_scores is not None else [scores.min()])),
                       scores.max(), 40)
    ax.hist(scores[labels == 0], bins=bins, alpha=0.6, label="test normal", color="#4c72b0")
    ax.hist(scores[labels == 1], bins=bins, alpha=0.6, label="test anomalous", color="#dd8452")
    if val_scores is not None and len(val_scores):
        ax.hist(val_scores, bins=bins, histtype="step", label="validation normal", color="k")
    for i, (name, thr) in enumerate(thresholds.items()):
        if thr is not None:
            ax.axvline(thr, ls="--", color=f"C{i + 2}", label=name)
    ax.set_xlabel("image anomaly score")
    ax.set_ylabel("images")
    ax.legend(fontsize=7)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
