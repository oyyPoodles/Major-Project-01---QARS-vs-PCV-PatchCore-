"""Timing and peak-memory measurement (CPU RSS and CUDA allocator)."""

from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from typing import Iterator, Optional


def process_peak_rss_mb() -> Optional[float]:
    """Peak resident memory of this process since start (MB); None if unknown."""
    try:
        import psutil

        info = psutil.Process(os.getpid()).memory_info()
        if hasattr(info, "peak_wset"):                 # Windows
            return info.peak_wset / 2 ** 20
    except ImportError:
        pass
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2 ** 20 if sys.platform == "darwin" else peak / 2 ** 10   # bytes vs KB
    except ImportError:
        return None


def current_rss_mb() -> Optional[float]:
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / 2 ** 20
    except ImportError:
        return None


def cuda_reset_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def cuda_peak_mb() -> Optional[float]:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 2 ** 20
    except ImportError:
        pass
    return None


def cuda_sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


@contextmanager
def timed() -> Iterator[dict]:
    """with timed() as t: ...; t["seconds"] afterwards (CUDA-synchronised)."""
    out: dict = {}
    cuda_sync()
    t0 = time.perf_counter()
    try:
        yield out
    finally:
        cuda_sync()
        out["seconds"] = time.perf_counter() - t0


def cuda_memory_snapshot() -> Optional[dict]:
    """Free/total device memory and allocator statistics (MB); None without CUDA."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
        return {"free_mb": free / 2 ** 20, "total_mb": total / 2 ** 20,
                "allocated_mb": torch.cuda.memory_allocated() / 2 ** 20,
                "reserved_mb": torch.cuda.memory_reserved() / 2 ** 20,
                "max_allocated_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
                "max_reserved_mb": torch.cuda.max_memory_reserved() / 2 ** 20}
    except ImportError:
        return None
