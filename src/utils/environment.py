"""Record software / hardware environment for experiment metadata."""

from __future__ import annotations

import importlib
import os
import platform
import subprocess
import sys
from pathlib import Path

_PACKAGES = ("torch", "torchvision", "anomalib", "timm", "lightning", "torchmetrics", "numpy",
             "scipy", "sklearn", "skimage", "PIL", "cv2", "pandas", "yaml")


def package_versions() -> dict[str, str | None]:
    out = {}
    for name in _PACKAGES:
        try:
            out[name] = getattr(importlib.import_module(name), "__version__", "unknown")
        except Exception:  # noqa: BLE001
            out[name] = None
    return out


def git_commit(root: Path) -> str | None:
    """Read-only: current commit hash if the project is a git repo."""
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def git_dirty(root: Path) -> bool | None:
    """Read-only: True if the working tree has uncommitted changes."""
    try:
        r = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=10)
        return (r.stdout.strip() != "") if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def code_version_file(root: Path) -> str | None:
    """CODE_VERSION.txt written by scripts/pack_code.py (code copied without .git)."""
    p = Path(root) / "CODE_VERSION.txt"
    return p.read_text().strip() if p.is_file() else None


def collect_environment(root: Path | None = None) -> dict:
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": package_versions(),
        "cuda_available": False,
        "cuda_version": None,
        "cudnn_version": None,
        "gpu_name": None,
        "torch_num_threads": None,
        "git_commit": git_commit(root) if root else None,
        "git_dirty": git_dirty(root) if root else None,
        "code_version_file": code_version_file(root) if root else None,
    }
    try:
        import torch

        env["torch_num_threads"] = torch.get_num_threads()
        env["cuda_available"] = torch.cuda.is_available()
        if env["cuda_available"]:
            env["cuda_version"] = torch.version.cuda
            env["cudnn_version"] = torch.backends.cudnn.version()
            env["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        import psutil

        env["ram_total_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    return env
