"""Coreset selection back-ends for PatchCore.

``anomalib``       Anomalib 2.9.1 ``KCenterGreedy`` unchanged (reference implementation).
``chunked_exact``  Same algorithm, same arithmetic, same random numbers; only the
                   per-iteration distance update is evaluated in row blocks into
                   pre-allocated buffers. Anomalib computes ``features - center`` for
                   ALL candidates each iteration (a fresh N x d temporary, ~260 MB for
                   AD 1 bottle, x 21k iterations): memory-bandwidth bound. Row blocks
                   stay cache-sized and allocate nothing per iteration.
                   The result is BITWISE IDENTICAL to ``anomalib`` (same selected
                   indices): verified by tests/test_coreset.py on CPU and by the AD 1
                   bottle comparison in docs/cpu_execution.md. It is not an approximation.

Rejected (documented in docs/cpu_execution.md): the matrix-vector form
||x||^2 - 2 x.c + ||c||^2 is ~6x faster but suffers catastrophic cancellation for
near-zero distances, so it would change which patches are selected.
"""

from __future__ import annotations

import torch

CORESET_IMPLS = ("anomalib", "chunked_exact")
DEFAULT_BLOCK_ROWS = 8192          # best of {2048, 8192, 32768} on the i7-1255U (scripts/profile_cpu.py)


def _kcenter_cls():
    from anomalib.models.components import KCenterGreedy

    return KCenterGreedy


class ChunkedKCenterGreedy(_kcenter_cls()):
    """Drop-in subclass: only ``update_distances`` differs (blockwise, in place)."""

    def __init__(self, embedding: torch.Tensor, sampling_ratio: float,
                 block_rows: int = DEFAULT_BLOCK_ROWS) -> None:
        super().__init__(embedding=embedding, sampling_ratio=sampling_ratio)
        self.block_rows = int(block_rows)
        self._buf: torch.Tensor | None = None

    def update_distances(self, cluster_center) -> None:  # noqa: D401 - same contract as Anomalib
        if cluster_center is None:
            return
        feats = self.features
        center = feats[cluster_center].squeeze()
        n, rows = feats.shape[0], self.block_rows
        if self._buf is None or self._buf.device != feats.device:
            self._buf = torch.empty((min(rows, n), feats.shape[1]), dtype=feats.dtype, device=feats.device)
        first = self.min_distances is None
        if first:
            self.min_distances = torch.empty((n, 1), dtype=feats.dtype, device=feats.device)
        md = self.min_distances
        for s in range(0, n, rows):
            e = min(n, s + rows)
            buf = self._buf[: e - s]
            torch.sub(feats[s:e], center, out=buf)
            dist = torch.linalg.vector_norm(buf, ord=2, dim=1, keepdim=True)   # == linalg.norm(ord=2, dim=1)
            if first:
                md[s:e] = dist
            else:
                torch.minimum(md[s:e], dist, out=md[s:e])


def select_coreset(candidates: torch.Tensor, ratio: float, impl: str = "anomalib") -> torch.Tensor:
    """k-center-greedy coreset of ``candidates`` (on their device) with the chosen back-end."""
    if impl not in CORESET_IMPLS:
        raise ValueError(f"unknown coreset_impl {impl!r}; choose from {CORESET_IMPLS}")
    cls = _kcenter_cls() if impl == "anomalib" else ChunkedKCenterGreedy
    return cls(embedding=candidates, sampling_ratio=ratio).sample_coreset()
