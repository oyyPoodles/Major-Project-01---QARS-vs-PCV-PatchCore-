"""Dataset inspection: readability, resolution, label and mask statistics.

This module only *reads* dataset files. All outputs are written to a separate
report directory (default ``results/dataset_inspection``).

Numbers produced here are descriptive statistics of the dataset files. They are
not experimental results.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from PIL import Image

from .base import CategoryIndex, Issue, MaskStatus, SampleRecord, Severity
from .dataset_registry import ManifestReport

log = logging.getLogger(__name__)

SATURATED_LEVEL = 250   # gray level counted as (near-)saturated
DARK_LEVEL = 5          # gray level counted as (near-)black


# ============================================================ per-file checks
def _rel(path: Optional[Path], root: Path) -> Optional[str]:
    if path is None:
        return None
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def inspect_record(record: SampleRecord, root: Path, decode: bool = True) -> dict:
    """Inspect one image (and its mask, if any). Never raises on bad files."""
    row: dict = {
        "benchmark": record.benchmark,
        "category": record.category,
        "split": record.split,
        "defect_type": record.defect_type,
        "condition": record.condition,
        "label": record.label,
        "mask_status": record.mask_status.value,
        "sample_id": record.sample_id,
        "filename": record.filename,
        "image_path": _rel(record.image_path, root),
        "mask_path": _rel(record.mask_path, root),
        "decode_checked": decode,
        "file_size_bytes": None,
        "readable": False,
        "error": None,
        "width": None,
        "height": None,
        "mode": None,
        "mean_intensity": None,
        "frac_saturated": None,
        "frac_dark": None,
        "mask_readable": None,
        "mask_error": None,
        "mask_width": None,
        "mask_height": None,
        "mask_size_match": None,
        "mask_binary": None,
        "mask_empty": None,
        "anomaly_fraction": None,
        "mask_regions": None,
    }
    try:
        row["file_size_bytes"] = record.image_path.stat().st_size
        with Image.open(record.image_path) as im:
            row["width"], row["height"] = im.size
            row["mode"] = im.mode
            if decode:
                im.load()  # full decode: detects truncated / corrupted data
                gray = np.asarray(im.convert("L").reduce(4) if min(im.size) >= 8 else im.convert("L"))
                row["mean_intensity"] = float(gray.mean())
                row["frac_saturated"] = float((gray >= SATURATED_LEVEL).mean())
                row["frac_dark"] = float((gray <= DARK_LEVEL).mean())
        row["readable"] = True
    except Exception as exc:  # noqa: BLE001 - report every failure mode
        row["error"] = f"{type(exc).__name__}: {exc}"

    if record.mask_status is MaskStatus.PRESENT and record.mask_path is not None:
        try:
            with Image.open(record.mask_path) as m:
                row["mask_width"], row["mask_height"] = m.size
                if decode:
                    arr = np.asarray(m.convert("L"))
                    values = np.unique(arr)
                    row["mask_binary"] = bool(np.isin(values, (0, 255)).all())
                    fg = arr > 0
                    row["mask_empty"] = not bool(fg.any())
                    row["anomaly_fraction"] = float(fg.mean())
                    row["mask_regions"] = _count_regions(fg)
            row["mask_readable"] = True
            if row["width"] is not None:
                row["mask_size_match"] = (row["mask_width"], row["mask_height"]) == (row["width"], row["height"])
        except Exception as exc:  # noqa: BLE001
            row["mask_readable"] = False
            row["mask_error"] = f"{type(exc).__name__}: {exc}"
    return row


def _count_regions(fg: np.ndarray) -> int:
    """Number of 8-connected foreground regions (relevant for AUPRO later)."""
    if not fg.any():
        return 0
    import cv2

    n, _ = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
    return int(n - 1)


def _row_issues(row: dict) -> list[Issue]:
    def mk(sev: Severity, kind: str, path: Optional[str], msg: str) -> Issue:
        return Issue(row["benchmark"], row["category"], sev, kind, Path(path) if path else None, msg)

    out = []
    if not row["readable"]:
        out.append(mk(Severity.ERROR, "unreadable_image", row["image_path"], row["error"] or "unreadable"))
    if row["mask_readable"] is False:
        out.append(mk(Severity.ERROR, "unreadable_mask", row["mask_path"], row["mask_error"] or "unreadable"))
    if row["mask_size_match"] is False:
        out.append(mk(Severity.ERROR, "mask_size_mismatch", row["mask_path"],
                      f"mask {row['mask_width']}x{row['mask_height']} vs image {row['width']}x{row['height']}"))
    if row["mask_binary"] is False:
        out.append(mk(Severity.WARNING, "non_binary_mask", row["mask_path"],
                      "Mask contains values other than 0/255."))
    if row["mask_empty"] is True:
        out.append(mk(Severity.WARNING, "empty_mask", row["mask_path"],
                      "Anomalous sample has an all-zero mask."))
    return out


# ============================================================ orchestration
@dataclass
class InspectionResult:
    root: Path
    decode_checked: bool
    records: pd.DataFrame
    issues: list[Issue] = field(default_factory=list)
    manifest: Optional[ManifestReport] = None

    def issues_frame(self) -> pd.DataFrame:
        cols = ["benchmark", "category", "severity", "kind", "path", "message"]
        return pd.DataFrame(
            [{"benchmark": i.benchmark, "category": i.category, "severity": i.severity.value,
              "kind": i.kind, "path": _rel(i.path, self.root) if i.path else None,
              "message": i.message} for i in self.issues],
            columns=cols,
        )


def inspect_indices(
    indices: Iterable[CategoryIndex],
    root: Path,
    decode: bool = True,
    workers: int = 8,
    manifest: Optional[ManifestReport] = None,
    progress: bool = True,
) -> InspectionResult:
    indices = list(indices)
    records = [r for idx in indices for r in idx.records]
    issues = [i for idx in indices for i in idx.issues]
    log.info("Inspecting %d images (decode=%s, workers=%d)", len(records), decode, workers)

    def work(rec: SampleRecord) -> dict:
        return inspect_record(rec, root, decode=decode)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        iterator = pool.map(work, records)
        if progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(iterator, total=len(records), desc="inspect", unit="img")
            except ImportError:  # pragma: no cover
                pass
        rows = list(iterator)

    for row in rows:
        issues.extend(_row_issues(row))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["label"] = df["label"].astype("Int64")
    return InspectionResult(root=root, decode_checked=decode, records=df, issues=issues, manifest=manifest)


# ============================================================ summaries
def _stats(series: pd.Series) -> Optional[dict]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return None
    return {"count": int(s.size), "min": float(s.min()), "median": float(s.median()),
            "mean": float(s.mean()), "max": float(s.max())}


def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per benchmark / category / split."""
    rows = []
    for (bench, cat, split), g in df.groupby(["benchmark", "category", "split"], sort=False):
        res = g.dropna(subset=["width"]).groupby(["width", "height"]).size()
        rows.append({
            "benchmark": bench,
            "category": cat,
            "split": split,
            "n_images": len(g),
            "n_normal": int((g["label"] == 0).sum()),
            "n_anomalous": int((g["label"] == 1).sum()),
            "n_unlabeled": int(g["label"].isna().sum()),
            "n_masks_present": int((g["mask_status"] == MaskStatus.PRESENT.value).sum()),
            "n_masks_missing": int((g["mask_status"] == MaskStatus.MISSING.value).sum()),
            "n_unreadable": int((~g["readable"]).sum()),
            "defect_types": ";".join(sorted(g["defect_type"].dropna().unique())),
            "conditions": ";".join(sorted(g["condition"].dropna().unique())),
            "resolutions": ";".join(f"{int(w)}x{int(h)}" for (w, h) in res.index),
            "modes": ";".join(sorted(g["mode"].dropna().unique())),
        })
    return pd.DataFrame(rows)


def build_summary(result: InspectionResult) -> dict:
    df = result.records
    issues = result.issues_frame()
    summary: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_root": str(result.root),
        "decode_checked": result.decode_checked,
        "note": "Descriptive dataset statistics only; no model results.",
        "manifest": result.manifest.to_dict() if result.manifest else None,
        "benchmarks": {},
        "unreadable_files": [],
        "issue_counts": {},
    }
    if df.empty:
        return summary

    for bench, g in df.groupby("benchmark", sort=False):
        masks = g[g["mask_status"] == MaskStatus.PRESENT.value]
        res = (g.dropna(subset=["width"]).groupby(["width", "height", "mode"]).size()
               .reset_index(name="count"))
        summary["benchmarks"][bench] = {
            "categories": sorted(g["category"].unique()),
            "n_images": len(g),
            "images_by_split": {k: int(v) for k, v in g["split"].value_counts().items()},
            "n_normal": int((g["label"] == 0).sum()),
            "n_anomalous": int((g["label"] == 1).sum()),
            "n_unlabeled": int(g["label"].isna().sum()),
            "label_counts_by_split": {
                split: {"normal": int((s["label"] == 0).sum()),
                        "anomalous": int((s["label"] == 1).sum()),
                        "unlabeled": int(s["label"].isna().sum())}
                for split, s in g.groupby("split", sort=False)
            },
            "masks": {
                "present": len(masks),
                "missing": int((g["mask_status"] == MaskStatus.MISSING.value).sum()),
                "withheld_samples": int((g["mask_status"] == MaskStatus.WITHHELD.value).sum()),
                "unreadable": int((masks["mask_readable"] == False).sum()),  # noqa: E712
                "size_mismatch": int((masks["mask_size_match"] == False).sum()),  # noqa: E712
                "non_binary": int((masks["mask_binary"] == False).sum()),  # noqa: E712
                "empty": int((masks["mask_empty"] == True).sum()),  # noqa: E712
                "anomaly_fraction": _stats(masks["anomaly_fraction"]),
                "regions_per_mask": _stats(masks["mask_regions"]),
            },
            "resolutions": [
                {"width": int(r.width), "height": int(r.height), "mode": r.mode, "count": int(r.count)}
                for r in res.itertuples()
            ],
            "file_size_bytes": _stats(g["file_size_bytes"]),
        }
        cond = g.dropna(subset=["condition"])
        if not cond.empty:
            summary["benchmarks"][bench]["conditions"] = {
                cat: {split: {c: int(n) for c, n in s["condition"].value_counts().sort_index().items()}
                      for split, s in cg.groupby("split", sort=False)}
                for cat, cg in cond.groupby("category", sort=False)
            }
            if result.decode_checked:
                summary["benchmarks"][bench]["mean_intensity_by_condition"] = {
                    cat: {c: round(float(v), 2) for c, v in
                          cg.groupby("condition")["mean_intensity"].mean().items()}
                    for cat, cg in cond.groupby("category", sort=False)
                }

    bad = df[~df["readable"]]
    summary["unreadable_files"] = [{"path": p, "error": e} for p, e in zip(bad["image_path"], bad["error"])]
    if not issues.empty:
        summary["issue_counts"] = {
            b: {f"{sev}:{kind}": int(n) for (sev, kind), n in g.groupby(["severity", "kind"]).size().items()}
            for b, g in issues.groupby("benchmark")
        }
    return summary


# ============================================================ writing
def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(type(o))


def write_reports(result: InspectionResult, out_dir: Path) -> dict:
    """Write CSV / JSON / Markdown reports. Returns the summary dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = build_summary(result)
    result.records.to_csv(out_dir / "records.csv", index=False)
    result.issues_frame().to_csv(out_dir / "issues.csv", index=False)
    cat = category_summary(result.records) if not result.records.empty else pd.DataFrame()
    cat.to_csv(out_dir / "category_summary.csv", index=False)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=_json_default)
    (out_dir / "summary.md").write_text(render_markdown(summary, cat), encoding="utf-8")
    return summary


def render_markdown(summary: dict, cat: pd.DataFrame) -> str:
    lines = ["# Dataset inspection report", "",
             f"- Generated: {summary['generated_at']}",
             f"- Dataset root: `{summary['dataset_root']}`",
             f"- Full decode check: {summary['decode_checked']}",
             "- Descriptive dataset statistics only; **no model results**.", ""]
    m = summary.get("manifest")
    if m:
        lines += ["## Manifest verification", "", f"- OK: **{m['ok']}**"]
        for b in m["missing"]:
            lines.append(f"- {b}: missing={m['missing'][b] or 'none'}, unlisted={m['unlisted'].get(b) or 'none'}")
        lines.append(f"- Unclaimed directories: {m['unclaimed_dirs'] or 'none'}")
        lines.append(f"- Ambiguous directories: {m['ambiguous_dirs'] or 'none'}")
        lines.append("")
    for bench, b in summary["benchmarks"].items():
        lines += [f"## {bench}", "",
                  f"- Categories ({len(b['categories'])}): {', '.join(b['categories'])}",
                  f"- Images: {b['n_images']} (normal {b['n_normal']}, anomalous {b['n_anomalous']}, "
                  f"unlabeled {b['n_unlabeled']})", "",
                  "| split | normal | anomalous | unlabeled |", "|---|---:|---:|---:|"]
        for split, c in b["label_counts_by_split"].items():
            lines.append(f"| {split} | {c['normal']} | {c['anomalous']} | {c['unlabeled']} |")
        mk = b["masks"]
        lines += ["", f"- Masks present: {mk['present']}, missing: {mk['missing']}, "
                      f"withheld (private test): {mk['withheld_samples']}, unreadable: {mk['unreadable']}, "
                      f"size mismatch: {mk['size_mismatch']}, non-binary: {mk['non_binary']}, empty: {mk['empty']}"]
        if mk["anomaly_fraction"]:
            af = mk["anomaly_fraction"]
            lines.append(f"- Anomalous-pixel fraction per mask: min {af['min']:.5f}, median {af['median']:.5f}, "
                         f"max {af['max']:.5f}")
        lines.append("- Resolutions: " + ", ".join(
            f"{r['width']}x{r['height']} {r['mode']} (n={r['count']})" for r in b["resolutions"]))
        if "mean_intensity_by_condition" in b:
            lines += ["", "Mean gray intensity by lighting condition (all splits):", ""]
            for c, vals in b["mean_intensity_by_condition"].items():
                lines.append(f"- {c}: " + ", ".join(f"{k}={v}" for k, v in vals.items()))
        lines.append("")
    if not cat.empty:
        lines += ["## Per-category / split counts", "",
                  "| benchmark | category | split | images | normal | anomalous | unlabeled | masks | missing masks | resolutions | modes |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
        for r in cat.itertuples():
            lines.append(f"| {r.benchmark} | {r.category} | {r.split} | {r.n_images} | {r.n_normal} | "
                         f"{r.n_anomalous} | {r.n_unlabeled} | {r.n_masks_present} | {r.n_masks_missing} | "
                         f"{r.resolutions} | {r.modes} |")
        lines.append("")
    lines += ["## Unreadable files", ""]
    lines += [f"- `{u['path']}`: {u['error']}" for u in summary["unreadable_files"]] or ["- none"]
    lines += ["", "## Issue counts", ""]
    if summary["issue_counts"]:
        for b, kinds in summary["issue_counts"].items():
            lines.append(f"- {b}: " + ", ".join(f"{k}={v}" for k, v in kinds.items()))
    else:
        lines.append("- none")
    lines.append("")
    return "\n".join(lines)


# ============================================================ figures
def _thumb(path: Path, size: int = 320) -> Optional[np.ndarray]:
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((size, size))
            return np.asarray(im)
    except Exception:  # noqa: BLE001
        return None


def _thumb_mask(path: Path, shape: tuple[int, int]) -> Optional[np.ndarray]:
    try:
        with Image.open(path) as m:
            # BOX (area) downscaling keeps any defect pixel visible; NEAREST would
            # drop the tiny MVTec AD 2 defects (median ~0.015% of the image).
            m = m.convert("L").resize((shape[1], shape[0]), Image.BOX)
            return np.asarray(m) > 0
    except Exception:  # noqa: BLE001
        return None


def _show(ax, root: Path, row: pd.Series, title: str) -> None:
    img = _thumb(root / row["image_path"])
    ax.set_axis_off()
    if img is None:
        ax.set_title(f"{title}\n(unreadable)", fontsize=7)
        return
    ax.imshow(img)
    if isinstance(row.get("mask_path"), str):
        mask = _thumb_mask(root / row["mask_path"], img.shape[:2])
        if mask is not None and mask.any():
            ax.contour(mask, levels=[0.5], colors="red", linewidths=0.8)
    ax.set_title(title, fontsize=7)


def make_figures(result: InspectionResult, out_dir: Path) -> list[Path]:
    """Small thumbnail figures for visual sanity checks. Returns written paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = result.records
    root = result.root
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if df.empty:
        return written
    ok = df[df["readable"]]

    # --- 1. label composition per category
    benches = list(df["benchmark"].unique())
    fig, axes = plt.subplots(1, len(benches), figsize=(6 * len(benches), 4), squeeze=False)
    for ax, bench in zip(axes[0], benches):
        g = df[df["benchmark"] == bench]
        counts = pd.DataFrame({
            "normal": g[g["label"] == 0].groupby("category").size(),
            "anomalous": g[g["label"] == 1].groupby("category").size(),
            "unlabeled": g[g["label"].isna()].groupby("category").size(),
        }).fillna(0).astype(int)
        counts = counts.loc[:, (counts > 0).any()]
        counts.plot(kind="bar", stacked=True, ax=ax, width=0.8,
                    color={"normal": "#4c72b0", "anomalous": "#dd8452", "unlabeled": "#9a9a9a"})
        ax.set_title(f"{bench}: images per category (all splits)")
        ax.set_xlabel("")
        ax.set_ylabel("images")
    fig.tight_layout()
    p = fig_dir / "image_counts.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    written.append(p)

    # --- 2. per-category samples (deterministic: first file of each group)
    for (bench, cat), g in ok.groupby(["benchmark", "category"], sort=False):
        panels: list[tuple[pd.Series, str]] = []
        for split in g["split"].unique():
            s = g[g["split"] == split]
            if s["label"].isna().all():
                panels.append((s.iloc[0], f"{split}\n(label withheld)"))
                continue
            for dt in sorted(s["defect_type"].dropna().unique()):
                sub = s[s["defect_type"] == dt]
                panels.append((sub.iloc[0], f"{split}/{dt}\n{sub.iloc[0]['filename']}"))
        panels = panels[:12]
        ncol = min(6, len(panels))
        nrow = int(np.ceil(len(panels) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.4 * nrow), squeeze=False)
        for ax in axes.ravel():
            ax.set_axis_off()
        for ax, (row, title) in zip(axes.ravel(), panels):
            _show(ax, root, row, title)
        fig.suptitle(f"{bench} / {cat}  (red contour = ground-truth mask)", fontsize=9)
        fig.tight_layout()
        p = fig_dir / f"samples_{bench}_{cat}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        written.append(p)

    # --- 3. MVTec AD 2: same anomalous scene under every lighting condition
    pub = ok[(ok["split"] == "test_public") & (ok["label"] == 1) & ok["condition"].notna()]
    for (bench, cat), g in pub.groupby(["benchmark", "category"], sort=False):
        sid = sorted(g["sample_id"].dropna().unique())[0]
        rows = g[g["sample_id"] == sid].sort_values("condition")
        fig, axes = plt.subplots(1, len(rows), figsize=(2.6 * len(rows), 2.6), squeeze=False)
        for ax, (_, row) in zip(axes[0], rows.iterrows()):
            _show(ax, root, row, row["condition"])
        fig.suptitle(f"{bench} / {cat}: test_public anomalous sample {sid} across lighting conditions",
                     fontsize=9)
        fig.tight_layout()
        p = fig_dir / f"conditions_{bench}_{cat}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        written.append(p)

    # --- 4. intensity distribution by condition (only with full decode)
    cond = ok.dropna(subset=["condition", "mean_intensity"])
    if not cond.empty:
        import seaborn as sns

        cats = list(cond["category"].unique())
        fig, axes = plt.subplots(1, len(cats), figsize=(5.5 * len(cats), 3.6), squeeze=False)
        for ax, cat in zip(axes[0], cats):
            c = cond[cond["category"] == cat]
            order = sorted(c["condition"].unique())
            sns.boxplot(data=c, x="condition", y="mean_intensity", order=order, ax=ax, color="#8fb3d9")
            ax.set_title(f"{cat}: mean gray intensity per image")
            ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        p = fig_dir / "intensity_by_condition.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        written.append(p)
    return written
