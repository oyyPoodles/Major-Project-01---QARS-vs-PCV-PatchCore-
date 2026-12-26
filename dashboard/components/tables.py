"""Table helpers (st.dataframe with consistent column formatting)."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

COLUMN_FORMATS = {
    "image_auroc": ("Image AUROC", "%.4f"), "pixel_auroc": ("Pixel AUROC", "%.4f"),
    "aupro": ("AUPRO", "%.4f"), "fit_s": ("Fit [s]", "%.0f"), "coreset_s": ("Coreset [s]", "%.0f"),
    "feature_extraction_s": ("Feature extr. [s]", "%.0f"), "infer_s_per_image": ("Infer [s/img]", "%.3f"),
    "knn_s_per_image": ("kNN [s/img]", "%.3f"), "memory_bank_size": ("Memory bank", "%d"),
    "peak_rss_mb": ("Peak RAM [MB]", "%.0f"), "min_avail_ram_mb": ("Min free RAM [MB]", "%.0f"),
    "n_test": ("Test images", "%d"), "n_train": ("Train images", "%d"),
}


def show(df: pd.DataFrame, columns: Optional[list[str]] = None, height: Optional[int] = None, **kw) -> None:
    if df is None or df.empty:
        st.caption("No rows.")
        return
    d = df[[c for c in (columns or df.columns) if c in df.columns]].copy()
    if "area_max_px" in d:      # runner stores an open upper bound for the 'large' bin as a huge sentinel
        d["area_max_px"] = d["area_max_px"].map(lambda v: "∞" if pd.notna(v) and v >= 1e9 else f"{v:,.0f}")
    cfg = {}
    for c in d.columns:
        if c in COLUMN_FORMATS:
            label, fmt = COLUMN_FORMATS[c]
            cfg[c] = st.column_config.NumberColumn(label, format=fmt)
    st.dataframe(d, hide_index=True, column_config=cfg, height=height or "auto", width="stretch", **kw)
