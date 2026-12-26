"""Central dashboard configuration: every path the dashboard may read comes from here.

The dashboard is strictly read-only. `safe_path` refuses any path outside the allowed roots
(the project directory and the configured dataset root), so no page can browse elsewhere.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROJECT_NAME = "QARS vs PCV"
PROJECT_TITLE = "Quality-Aware Reliability Scoring vs Process-Conditioned Visual Anomaly Detection"
PROJECT_OBJECTIVE = (
    "Reliability and process-conditioned learning for industrial anomaly detection under "
    "unseen operating conditions. Baseline: PatchCore on MVTec AD and MVTec AD 2."
)

CONFIGS_DIR = PROJECT_ROOT / "configs"
DATASET_CONFIG = CONFIGS_DIR / "dataset.yaml"
RESULTS_DIR = PROJECT_ROOT / "results"
PATCHCORE_RESULTS = RESULTS_DIR / "patchcore"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints" / "patchcore"
LOGS_DIR = RESULTS_DIR / "logs"
INSPECTION_DIR = RESULTS_DIR / "dataset_inspection"
DOCS_DIR = PROJECT_ROOT / "docs"
SRC_DIR = PROJECT_ROOT / "src"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
CSS_FILE = Path(__file__).resolve().parent / "styles" / "custom.css"

# Experiment shown by default (the validated AD1 baseline); others are discoverable.
DEFAULT_AD1_EXPERIMENT = "ad1_patchcore_256"
AD1_BENCHMARK = "mvtec_ad1"
AD2_BENCHMARK = "mvtec_ad2"

# Directories under results/patchcore that are never benchmark results.
SMOKE_MARKERS = ("SMOKE", "DEBUG")
ARCHIVE_MARKER = "__archived_"

# A defect-size / defect-type metric resting on fewer regions/images than this is flagged.
LOW_SUPPORT_THRESHOLD = 10
# A gap between watchdog samples longer than this (s) means the machine was suspended.
SAMPLE_GAP_S = 10.0

DEFAULT_REFRESH_S = 30
REFRESH_CHOICES = (5, 10, 30, 60, 120)


def allowed_roots() -> list[Path]:
    roots = [PROJECT_ROOT]
    ds = dataset_root()
    if ds is not None:
        roots.append(ds)
    return roots


def safe_path(path: Path | str, roots: Optional[list[Path]] = None) -> Path:
    """Resolve `path` and refuse it unless it lies inside an allowed root."""
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p = p.resolve()
    for root in roots or allowed_roots():
        if p == root.resolve() or p.is_relative_to(root.resolve()):
            return p
    raise PermissionError(f"path outside the dashboard's allowed roots: {p}")


def _dataset_cfg() -> dict:
    try:
        with open(DATASET_CONFIG, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError):
        return {}


def dataset_root() -> Optional[Path]:
    """Same precedence as src.data.dataset_registry: $QARS_DATASET_ROOT > config value."""
    cfg = _dataset_cfg()
    raw = os.environ.get("QARS_DATASET_ROOT") or cfg.get("dataset_root")
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def benchmark_categories(benchmark: str) -> list[str]:
    """Category manifest from configs/dataset.yaml (never hardcoded here)."""
    return list(_dataset_cfg().get("benchmarks", {}).get(benchmark, {}).get("categories", []))


def benchmark_meta(benchmark: str) -> dict:
    return dict(_dataset_cfg().get("benchmarks", {}).get(benchmark, {}))
